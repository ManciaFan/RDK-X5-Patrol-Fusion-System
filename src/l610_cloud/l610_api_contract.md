# L610 Remote Agent V1 云端 API 约定

`cloud_base_url` 从 `l610_remote_config.json` 读取，例如：

```text
http://your-cloud-server:5001
```

Agent 不写死云端地址。

## 1. 心跳

```text
POST {cloud_base_url}/api/l610/heartbeat
Content-Type: application/json
```

```json
{
  "device_id": "rdk_x5_car_001",
  "timestamp": "...",
  "online": true,
  "network": {
    "interface": "...",
    "route": "...",
    "ip": "...",
    "default_route": "...",
    "ip_list": "...",
    "candidate_l610_interface": "...",
    "cloud_reachable": true
  }
}
```

## 2. 状态上报

```text
POST {cloud_base_url}/api/l610/status
Content-Type: application/json
```

```json
{
  "device_id": "rdk_x5_car_001",
  "timestamp": "...",
  "mode": "...",
  "camera_ok": true,
  "yolo_ok": true,
  "display_fps": 13.2,
  "yolo_fps": 2.0,
  "person_count": 1,
  "nearest_target": {},
  "thermal_status_text": "YES",
  "lidar_ok": true,
  "view_mode": "fusion",
  "alarm_active": true
}
```

## 3. 报警上报

```text
POST {cloud_base_url}/api/l610/alarm
Content-Type: application/json
```

```json
{
  "device_id": "rdk_x5_car_001",
  "event_id": "...",
  "timestamp": "...",
  "type": "person_detected",
  "level": "warning",
  "class_name": "person",
  "confidence": 0.88,
  "distance_m": 2.3,
  "thermal_status_text": "YES",
  "message": "Person detected by RDK X5 patrol terminal"
}
```

## 4. 最新截图上传

```text
POST {cloud_base_url}/api/l610/snapshot
Content-Type: multipart/form-data
```

字段：

- `device_id`
- `timestamp`
- `reason`: `manual_request` / `periodic` / `alarm`
- `image`: `latest_snapshot.jpg`

## 5. 事件截图上传

```text
POST {cloud_base_url}/api/l610/event_snapshot
Content-Type: multipart/form-data
```

字段：

- `device_id`
- `event_id`
- `timestamp`
- `event_type`
- `image`: `event_snapshot.jpg`

## 6. 命令轮询

```text
GET {cloud_base_url}/api/l610/commands?device_id=rdk_x5_car_001
```

期望返回：

```json
{
  "ok": true,
  "commands": [
    {
      "command_id": "cmd_001",
      "action": "request_snapshot",
      "params": {},
      "created_at": "..."
    }
  ]
}
```

## 7. 命令确认

```text
POST {cloud_base_url}/api/l610/command_ack
Content-Type: application/json
```

```json
{
  "device_id": "rdk_x5_car_001",
  "command_id": "cmd_001",
  "action": "request_snapshot",
  "status": "done",
  "message": "snapshot uploaded"
}
```

`status` 可为：

- `done`
- `failed`
- `rejected`

## 8. 允许的任务级命令

- `emergency_stop`
- `start_patrol`
- `stop_patrol`
- `standby`
- `request_snapshot`
- `alarm_on`
- `alarm_off`

除 `request_snapshot` / `alarm_on` / `alarm_off` 外，其它任务命令只转发到本地：

```text
POST http://127.0.0.1:8080/api/local/control
```

Agent 不直接操作串口，也不发布 `/cmd_vel`。
