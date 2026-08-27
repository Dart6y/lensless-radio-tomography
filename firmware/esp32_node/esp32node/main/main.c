#include <stdio.h>
#include <string.h>
#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <unistd.h>

#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/event_groups.h"
#include "freertos/queue.h"

#include "esp_now.h"
#include "esp_event.h"
#include "esp_log.h"
#include "esp_netif.h"
#include "esp_system.h"
#include "esp_timer.h"
#include "esp_wifi.h"
#include "nvs_flash.h"
#include "sdkconfig.h"

#ifndef CONFIG_RTI_NODE_ID
#define CONFIG_RTI_NODE_ID 1
#endif

#ifndef CONFIG_RTI_WIFI_SSID
#define CONFIG_RTI_WIFI_SSID "YOUR_WIFI_SSID"
#endif

#ifndef CONFIG_RTI_WIFI_PASSWORD
#define CONFIG_RTI_WIFI_PASSWORD ""
#endif

#ifndef CONFIG_RTI_UDP_TARGET_IP
#define CONFIG_RTI_UDP_TARGET_IP "192.0.2.100"
#endif

#ifndef CONFIG_RTI_UDP_TARGET_PORT
#define CONFIG_RTI_UDP_TARGET_PORT 5555
#endif

#ifndef CONFIG_RTI_UDP_SEND_INTERVAL_MS
#define CONFIG_RTI_UDP_SEND_INTERVAL_MS 1000
#endif

#ifndef CONFIG_RTI_NODE_COUNT
#define CONFIG_RTI_NODE_COUNT 6
#endif

#ifndef CONFIG_RTI_ESPNOW_SLOT_MS
#define CONFIG_RTI_ESPNOW_SLOT_MS 300
#endif

#ifndef CONFIG_RTI_ESPNOW_CYCLE_GUARD_MS
#define CONFIG_RTI_ESPNOW_CYCLE_GUARD_MS 20
#endif

#define RTI_ESPNOW_BEACON_VERSION 1
#define RTI_MEASUREMENT_QUEUE_LENGTH 64

static const char *TAG = "wifi_connect";
static const char *UDP_TAG = "udp_sender";
static const char *ESPNOW_TAG = "espnow_stage1d";
static EventGroupHandle_t wifi_event_group;
static const int WIFI_CONNECTED_BIT = BIT0;
static const int WIFI_FAIL_BIT = BIT1;
static const int UDP_MAX_CONSECUTIVE_FAILURES = 5;
static int retry_num = 0;
static QueueHandle_t measurement_queue = NULL;
static const uint8_t ESPNOW_BROADCAST_ADDR[ESP_NOW_ETH_ALEN] = {
    0xff, 0xff, 0xff, 0xff, 0xff, 0xff
};

typedef enum {
    RTI_MEASUREMENT_SOURCE_AP_RSSI = 0,
    RTI_MEASUREMENT_SOURCE_ESPNOW = 1,
} rti_measurement_source_t;

typedef struct {
    uint8_t tx;
    uint8_t rx;
    int rssi;
    uint32_t seq;
    int64_t node_ts_ms;
    rti_measurement_source_t source;
} rti_measurement_t;

typedef struct __attribute__((packed)) {
    uint8_t version;
    uint8_t tx_node_id;
    uint32_t seq;
    int64_t tx_node_ts_ms;
} rti_espnow_beacon_t;

static void wifi_event_handler(void *arg, esp_event_base_t event_base,
                               int32_t event_id, void *event_data)
{
    if (event_base == WIFI_EVENT && event_id == WIFI_EVENT_STA_START) {
        esp_wifi_connect();
    } else if (event_base == WIFI_EVENT && event_id == WIFI_EVENT_STA_DISCONNECTED) {
        xEventGroupClearBits(wifi_event_group, WIFI_CONNECTED_BIT);
        if (retry_num < 10) {
            esp_wifi_connect();
            retry_num++;
            ESP_LOGI(TAG, "Retrying connection...");
        } else {
            xEventGroupSetBits(wifi_event_group, WIFI_FAIL_BIT);
        }
        ESP_LOGI(TAG, "Failed to connect to AP");
    } else if (event_base == IP_EVENT && event_id == IP_EVENT_STA_GOT_IP) {
        ip_event_got_ip_t *event = (ip_event_got_ip_t *) event_data;
        ESP_LOGI(TAG, "Got IP: " IPSTR, IP2STR(&event->ip_info.ip));
        retry_num = 0;
        xEventGroupSetBits(wifi_event_group, WIFI_CONNECTED_BIT);
        ESP_ERROR_CHECK(esp_wifi_set_ps(WIFI_PS_NONE));
    }
}

static int get_current_ap_rssi(void)
{
    wifi_ap_record_t ap_info;
    esp_err_t err = esp_wifi_sta_get_ap_info(&ap_info);
    if (err != ESP_OK) {
        ESP_LOGW(UDP_TAG, "Failed to read AP RSSI: %s", esp_err_to_name(err));
        return 0;
    }
    return ap_info.rssi;
}

static int create_connected_udp_socket(const struct sockaddr_in *dest_addr)
{
    int sock = socket(AF_INET, SOCK_DGRAM, IPPROTO_IP);
    if (sock < 0) {
        int saved_errno = errno;
        ESP_LOGE(
            UDP_TAG,
            "UDP socket create failed: errno=%d (%s)",
            saved_errno,
            strerror(saved_errno)
        );
        return -1;
    }

    if (connect(sock, (const struct sockaddr *) dest_addr, sizeof(*dest_addr)) < 0) {
        int saved_errno = errno;
        ESP_LOGE(
            UDP_TAG,
            "UDP socket connect failed: errno=%d (%s), target=%s:%d",
            saved_errno,
            strerror(saved_errno),
            CONFIG_RTI_UDP_TARGET_IP,
            CONFIG_RTI_UDP_TARGET_PORT
        );
        close(sock);
        return -1;
    }

    ESP_LOGI(UDP_TAG, "UDP socket connected to %s:%d", CONFIG_RTI_UDP_TARGET_IP, CONFIG_RTI_UDP_TARGET_PORT);
    return sock;
}

static bool send_udp_measurement(
    int *sock,
    uint8_t tx,
    uint8_t rx,
    int rssi,
    uint32_t seq,
    int64_t node_ts,
    int *consecutive_failures
)
{
    char payload[128];
    int len = snprintf(
        payload,
        sizeof(payload),
        "{\"tx\":%u,\"rx\":%u,\"rssi\":%d,\"seq\":%lu,\"node_ts\":%lld}",
        (unsigned int) tx,
        (unsigned int) rx,
        rssi,
        (unsigned long) seq,
        (long long) node_ts
    );

    if (len < 0 || len >= (int) sizeof(payload)) {
        ESP_LOGE(UDP_TAG, "UDP JSON payload formatting failed");
        return false;
    }

    int sent = send(*sock, payload, len, 0);
    if (sent < 0) {
        int saved_errno = errno;
        (*consecutive_failures)++;
        ESP_LOGE(
            UDP_TAG,
            "UDP send failed: errno=%d (%s), seq=%lu, consecutive_failures=%d",
            saved_errno,
            strerror(saved_errno),
            (unsigned long) seq,
            *consecutive_failures
        );

        if (*consecutive_failures >= UDP_MAX_CONSECUTIVE_FAILURES) {
            ESP_LOGW(
                UDP_TAG,
                "Closing UDP socket after %d consecutive failures; backing off before reconnect",
                *consecutive_failures
            );
            if (*sock >= 0) {
                close(*sock);
            }
            *sock = -1;
            *consecutive_failures = 0;
            vTaskDelay(pdMS_TO_TICKS(2000));
        } else if (saved_errno == ENOMEM) {
            vTaskDelay(pdMS_TO_TICKS(1000));
        }
        return false;
    }

    ESP_LOGI(UDP_TAG, "Sent UDP packet: %s", payload);
    *consecutive_failures = 0;
    return true;
}

static void espnow_recv_cb(const esp_now_recv_info_t *info, const uint8_t *data, int len)
{
    if (data == NULL || len != sizeof(rti_espnow_beacon_t)) {
        ESP_LOGW(ESPNOW_TAG, "ESP-NOW packet received with invalid length: %d", len);
        return;
    }

    rti_espnow_beacon_t beacon;
    memcpy(&beacon, data, sizeof(beacon));

    if (beacon.version != RTI_ESPNOW_BEACON_VERSION) {
        ESP_LOGW(ESPNOW_TAG, "ESP-NOW beacon ignored: unsupported version=%u", beacon.version);
        return;
    }

    if (beacon.tx_node_id == CONFIG_RTI_NODE_ID) {
        return;
    }

    if (beacon.tx_node_id < 1 || beacon.tx_node_id > CONFIG_RTI_NODE_COUNT) {
        ESP_LOGW(ESPNOW_TAG, "ESP-NOW beacon ignored: tx_node_id=%u", beacon.tx_node_id);
        return;
    }

    if (info == NULL || info->rx_ctrl == NULL) {
        ESP_LOGW(ESPNOW_TAG, "ESP-NOW beacon ignored: RSSI metadata unavailable");
        return;
    }

    rti_measurement_t measurement = {
        .tx = beacon.tx_node_id,
        .rx = CONFIG_RTI_NODE_ID,
        .rssi = info->rx_ctrl->rssi,
        .seq = beacon.seq,
        .node_ts_ms = esp_timer_get_time() / 1000,
        .source = RTI_MEASUREMENT_SOURCE_ESPNOW,
    };

    ESP_LOGI(
        ESPNOW_TAG,
        "ESP-NOW beacon received: tx=%u, rx=%u, seq=%lu, RSSI=%d",
        (unsigned int) measurement.tx,
        (unsigned int) measurement.rx,
        (unsigned long) measurement.seq,
        measurement.rssi
    );

    if (measurement_queue == NULL ||
        xQueueSend(measurement_queue, &measurement, 0) != pdTRUE) {
        ESP_LOGW(ESPNOW_TAG, "ESP-NOW measurement queue full; dropping measurement");
    }
}

static void espnow_send_cb(const esp_now_send_info_t *tx_info, esp_now_send_status_t status)
{
    (void) tx_info;
    ESP_LOGI(
        ESPNOW_TAG,
        "ESP-NOW send callback: %s",
        status == ESP_NOW_SEND_SUCCESS ? "success" : "fail"
    );
}

static esp_err_t rti_espnow_init(void)
{
    esp_err_t err = esp_now_init();
    if (err != ESP_OK) {
        ESP_LOGE(ESPNOW_TAG, "esp_now_init failed: %s", esp_err_to_name(err));
        return err;
    }

    err = esp_now_register_recv_cb(espnow_recv_cb);
    if (err != ESP_OK) {
        ESP_LOGE(ESPNOW_TAG, "esp_now_register_recv_cb failed: %s", esp_err_to_name(err));
        return err;
    }

    err = esp_now_register_send_cb(espnow_send_cb);
    if (err != ESP_OK) {
        ESP_LOGE(ESPNOW_TAG, "esp_now_register_send_cb failed: %s", esp_err_to_name(err));
        return err;
    }

    esp_now_peer_info_t peer_info = {0};
    memcpy(peer_info.peer_addr, ESPNOW_BROADCAST_ADDR, ESP_NOW_ETH_ALEN);
    peer_info.channel = 0;
    peer_info.ifidx = WIFI_IF_STA;
    peer_info.encrypt = false;

    err = esp_now_add_peer(&peer_info);
    if (err != ESP_OK && err != ESP_ERR_ESPNOW_EXIST) {
        ESP_LOGE(ESPNOW_TAG, "esp_now_add_peer broadcast failed: %s", esp_err_to_name(err));
        return err;
    }

    ESP_LOGI(ESPNOW_TAG, "ESP-NOW skeleton initialised with broadcast peer");
    return ESP_OK;
}

static void espnow_beacon_task(void *pvParameters)
{
    (void) pvParameters;

    if (CONFIG_RTI_NODE_ID < 1 || CONFIG_RTI_NODE_ID > CONFIG_RTI_NODE_COUNT) {
        ESP_LOGE(
            ESPNOW_TAG,
            "Invalid node_id=%d for node_count=%d; ESP-NOW beacon task stopped",
            CONFIG_RTI_NODE_ID,
            CONFIG_RTI_NODE_COUNT
        );
        vTaskDelete(NULL);
        return;
    }

    const uint32_t my_slot = (uint32_t) CONFIG_RTI_NODE_ID - 1;
    const uint32_t slot_ms = CONFIG_RTI_ESPNOW_SLOT_MS;
    const uint32_t cycle_ms = CONFIG_RTI_NODE_COUNT * CONFIG_RTI_ESPNOW_SLOT_MS;
    const uint32_t guard_ms = CONFIG_RTI_ESPNOW_CYCLE_GUARD_MS;
    uint32_t espnow_seq = 1;
    int64_t last_sent_cycle = -1;

    ESP_LOGI(
        ESPNOW_TAG,
        "ESP-NOW beacon task started: node_id=%d, slot=%lu, cycle_ms=%lu",
        CONFIG_RTI_NODE_ID,
        (unsigned long) my_slot,
        (unsigned long) cycle_ms
    );

    while (1) {
        xEventGroupWaitBits(
            wifi_event_group,
            WIFI_CONNECTED_BIT,
            pdFALSE,
            pdFALSE,
            portMAX_DELAY
        );

        int64_t now_ms = esp_timer_get_time() / 1000;
        int64_t current_cycle = now_ms / cycle_ms;
        uint32_t position_in_cycle = (uint32_t) (now_ms % cycle_ms);
        uint32_t current_slot = position_in_cycle / slot_ms;
        uint32_t position_in_slot = position_in_cycle - (current_slot * slot_ms);

        if (current_slot == my_slot &&
            position_in_slot >= guard_ms &&
            current_cycle != last_sent_cycle) {
            rti_espnow_beacon_t beacon = {
                .version = RTI_ESPNOW_BEACON_VERSION,
                .tx_node_id = CONFIG_RTI_NODE_ID,
                .seq = espnow_seq,
                .tx_node_ts_ms = now_ms,
            };

            esp_err_t err = esp_now_send(
                ESPNOW_BROADCAST_ADDR,
                (const uint8_t *) &beacon,
                sizeof(beacon)
            );

            last_sent_cycle = current_cycle;
            if (err == ESP_OK) {
                ESP_LOGI(
                    ESPNOW_TAG,
                    "ESP-NOW beacon sent: tx=%d, seq=%lu",
                    CONFIG_RTI_NODE_ID,
                    (unsigned long) espnow_seq
                );
                espnow_seq++;
            } else {
                ESP_LOGW(ESPNOW_TAG, "ESP-NOW beacon send failed: %s", esp_err_to_name(err));
            }
        }

        vTaskDelay(pdMS_TO_TICKS(10));
    }
}

static void udp_sender_task(void *pvParameters)
{
    (void) pvParameters;

    xEventGroupWaitBits(
        wifi_event_group,
        WIFI_CONNECTED_BIT,
        pdFALSE,
        pdFALSE,
        portMAX_DELAY
    );

    ESP_LOGI(
        UDP_TAG,
        "UDP sender started: node_id=%d, target=%s:%d, interval_ms=%d",
        CONFIG_RTI_NODE_ID,
        CONFIG_RTI_UDP_TARGET_IP,
        CONFIG_RTI_UDP_TARGET_PORT,
        CONFIG_RTI_UDP_SEND_INTERVAL_MS
    );

    struct sockaddr_in dest_addr = {
        .sin_family = AF_INET,
        .sin_port = htons(CONFIG_RTI_UDP_TARGET_PORT),
    };
    inet_pton(AF_INET, CONFIG_RTI_UDP_TARGET_IP, &dest_addr.sin_addr);

    uint32_t ap_seq = 1;
    int sock = -1;
    int consecutive_failures = 0;
    int64_t next_ap_send_ms = 0;

    while (1) {
        EventBits_t bits = xEventGroupGetBits(wifi_event_group);
        if ((bits & WIFI_CONNECTED_BIT) == 0) {
            ESP_LOGW(UDP_TAG, "Wi-Fi disconnected, waiting before UDP send");
            if (sock >= 0) {
                close(sock);
                sock = -1;
            }
            consecutive_failures = 0;
            xEventGroupWaitBits(
                wifi_event_group,
                WIFI_CONNECTED_BIT,
                pdFALSE,
                pdFALSE,
                portMAX_DELAY
            );
            continue;
        }

        if (sock < 0) {
            sock = create_connected_udp_socket(&dest_addr);
            if (sock < 0) {
                vTaskDelay(pdMS_TO_TICKS(CONFIG_RTI_UDP_SEND_INTERVAL_MS));
                continue;
            }
            consecutive_failures = 0;
        }

        rti_measurement_t measurement;
        for (int i = 0; i < 8; i++) {
            if (measurement_queue == NULL ||
                xQueueReceive(measurement_queue, &measurement, 0) != pdTRUE) {
                break;
            }

            bool sent = send_udp_measurement(
                &sock,
                measurement.tx,
                measurement.rx,
                measurement.rssi,
                measurement.seq,
                measurement.node_ts_ms,
                &consecutive_failures
            );

            if (sent && measurement.source == RTI_MEASUREMENT_SOURCE_ESPNOW) {
                ESP_LOGI(
                    ESPNOW_TAG,
                    "ESP-NOW UDP forwarded: %u->%u RSSI=%d seq=%lu",
                    (unsigned int) measurement.tx,
                    (unsigned int) measurement.rx,
                    measurement.rssi,
                    (unsigned long) measurement.seq
                );
            }

            if (sock < 0) {
                break;
            }
        }

        if (sock >= 0) {
            int64_t now_ms = esp_timer_get_time() / 1000;
            if (now_ms >= next_ap_send_ms) {
                // rx=0 means AP RSSI proof-of-life mode, not full directed ESP32-to-ESP32 RTI sensing.
                if (send_udp_measurement(
                        &sock,
                        CONFIG_RTI_NODE_ID,
                        0,
                        get_current_ap_rssi(),
                        ap_seq,
                        now_ms,
                        &consecutive_failures
                    )) {
                    ap_seq++;
                }
                next_ap_send_ms = now_ms + CONFIG_RTI_UDP_SEND_INTERVAL_MS;
            }
        }

        vTaskDelay(pdMS_TO_TICKS(20));
    }
}

static void wifi_init_sta(void)
{
    wifi_event_group = xEventGroupCreate();

    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());
    esp_netif_create_default_wifi_sta();

    wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&cfg));

    esp_event_handler_instance_t instance_any_id;
    esp_event_handler_instance_t instance_got_ip;

    ESP_ERROR_CHECK(esp_event_handler_instance_register(
        WIFI_EVENT,
        ESP_EVENT_ANY_ID,
        &wifi_event_handler,
        NULL,
        &instance_any_id));

    ESP_ERROR_CHECK(esp_event_handler_instance_register(
        IP_EVENT,
        IP_EVENT_STA_GOT_IP,
        &wifi_event_handler,
        NULL,
        &instance_got_ip));

    wifi_config_t wifi_config = {
        .sta = {
            .ssid = CONFIG_RTI_WIFI_SSID,
            .password = CONFIG_RTI_WIFI_PASSWORD,
            .threshold.authmode = WIFI_AUTH_WPA2_PSK,
        },
    };

    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
    ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_STA, &wifi_config));
    ESP_ERROR_CHECK(esp_wifi_start());
    ESP_ERROR_CHECK(esp_wifi_set_ps(WIFI_PS_NONE));

    ESP_LOGI(TAG, "wifi_init_sta finished.");

    EventBits_t bits = xEventGroupWaitBits(
        wifi_event_group,
        WIFI_CONNECTED_BIT | WIFI_FAIL_BIT,
        pdFALSE,
        pdFALSE,
        portMAX_DELAY
    );

    if (bits & WIFI_CONNECTED_BIT) {
        ESP_LOGI(TAG, "Connected to SSID: %s", CONFIG_RTI_WIFI_SSID);
    } else if (bits & WIFI_FAIL_BIT) {
        ESP_LOGI(TAG, "Failed to connect to SSID: %s", CONFIG_RTI_WIFI_SSID);
    } else {
        ESP_LOGE(TAG, "Unexpected event");
    }
}

void app_main(void)
{
    esp_err_t ret = nvs_flash_init();
    if (ret == ESP_ERR_NVS_NO_FREE_PAGES || ret == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        ret = nvs_flash_init();
    }
    ESP_ERROR_CHECK(ret);

    wifi_init_sta();

    measurement_queue = xQueueCreate(RTI_MEASUREMENT_QUEUE_LENGTH, sizeof(rti_measurement_t));
    if (measurement_queue == NULL) {
        ESP_LOGE(ESPNOW_TAG, "Failed to create ESP-NOW measurement queue; AP RSSI UDP mode will continue");
    }

    esp_err_t espnow_err = rti_espnow_init();
    if (espnow_err != ESP_OK) {
        ESP_LOGE(ESPNOW_TAG, "ESP-NOW skeleton init failed; AP RSSI UDP mode will continue");
    }

    if (espnow_err == ESP_OK) {
#ifdef CONFIG_RTI_ENABLE_ESPNOW_RTI
        xTaskCreate(espnow_beacon_task, "espnow_beacon_task", 4096, NULL, 4, NULL);
#else
        ESP_LOGW(ESPNOW_TAG, "ESP-NOW beacon task disabled by config");
#endif
    }

    xTaskCreate(udp_sender_task, "udp_sender_task", 4096, NULL, 5, NULL);

    while (1) {
        vTaskDelay(pdMS_TO_TICKS(5000));
    }
}
