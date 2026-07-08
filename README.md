# RDK X5 Patrol Perception Terminal and Dual-Light-Radar Fusion Cloud Collaboration System

This repository presents a public demo version of an edge-cloud patrol vehicle system built around the **RDK X5** platform. It combines **visible-light RGB**, **infrared thermal imaging**, and **LiDAR** for multi-modal perception, local control, and remote cloud coordination.

## Project Overview

- Edge intelligence is performed on the **RDK X5**, including BPU-based YOLO person detection.
- **Tri-modal fusion** unites RGB vision, thermal heat signature confirmation, and LiDAR distance awareness.
- A **local web-based control console** provides live video streaming, mode switching (RGB / Thermal / Fusion), vehicle control, emergency stop, and recording management.
- A **4G L610 remote link** supports cloud status reporting, screenshot upload, alarm reporting, and remote command queue execution with acknowledgment.

## Key Features

- 🎯 Visible light + Infrared thermal + LiDAR tri-modal perception
- 🧠 RDK X5 BPU YOLO real-time human detection and thermal confirmation (Thermal YES / Thermal NO)
- 🌐 Local Web console for real-time monitoring and vehicle control
- 🤖 ROS2 `/cmd_vel` → chassis_driver → serial → STM32 chassis control
- 📡 L610 4G cloud communication with command queue and acknowledgment
- 📹 Multi-view switching (RGB, thermal, fusion), recording and screenshot management
- 🛡️ Safety-aware LiDAR obstacle avoidance

## System Architecture

```
┌─────────────────────────────────────────────┐
│                  Cloud Layer                  │
│  Remote Supervision Platform                  │
│  http://your-cloud-server:5001               │
│  (Status, Alarm, Command, Snapshot API)      │
└──────────────────┬──────────────────────────┘
                   │ L610 4G ECM
┌──────────────────┴──────────────────────────┐
│               Edge Layer (RDK X5)            │
│  ┌─────────────────────────────────────────┐ │
│  │  Local Web Console (Flask + HTML/CSS/JS)│ │
│  │     http://rdk.local:8080               │ │
│  └─────────────────────────────────────────┘ │
│  ┌──────┐ ┌──────────┐ ┌──────┐ ┌────────┐ │
│  │ RGB  │ │ Thermal   │ │LiDAR │ │ BPU    │ │
│  │ Cam  │ │ Camera    │ │N10   │ │ YOLO   │ │
│  └──────┘ └──────────┘ └──────┘ └────────┘ │
│  ┌─────────────────────────────────────────┐ │
│  │ ROS2 /cmd_vel → chassis_driver → STM32  │ │
│  └─────────────────────────────────────────┘ │
└──────────────────────────────────────────────┘
```

## Hardware

- **RDK X5** edge computing board (main controller)
- **RGB / night vision camera** (visible light perception)
- **Thermal UVC imaging module** (infrared heat detection)
- **Leishen N10 LiDAR** (laser ranging and obstacle detection)
- **STM32-based chassis controller** (serial motor control)
- **L610 4G ECM module** (wide-area network communication)

## Software

- Python 3.10, ROS2 Humble, PySide6, OpenCV
- RDK X5 BPU inference for real-time YOLO person detection
- Multi-modal fusion with thermal overlay and LiDAR distance
- Local web-based dashboard with MJPEG streaming
- Cloud bridge with L610 4G for remote supervision
- Modular components in `video_demo/`, `cloud_fusion_bridge/`, `dual_link_demo/`, etc.

## Demo

- Open local console: `http://rdk.local:8080`
- Cloud endpoint (placeholder): `http://your-cloud-server:5001`

<iframe src="//player.bilibili.com/player.html?isOutside=true&aid=116885672696486&bvid=BV1WJM56NEPe&cid=39772029949&p=1" scrolling="no" border="0" frameborder="no" framespacing="0" allowfullscreen="true"></iframe>