"""图像叠加工具：绘制运行状态和真实 YOLO 检测框。"""

from __future__ import annotations

from typing import Any, Dict, Iterable, Optional, Tuple

import cv2


def _draw_text(
    frame,
    text: str,
    position: tuple[int, int],
    color: tuple[int, int, int] = (255, 255, 255),
    scale: float = 0.55,
) -> None:
    """绘制带黑色描边的文字，兼顾明暗背景。"""
    cv2.putText(
        frame,
        text,
        position,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        (0, 0, 0),
        3,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        text,
        position,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        1,
        cv2.LINE_AA,
    )


def _draw_yolo_boxes(
    frame,
    detections: Iterable[Dict[str, Any]],
    source_size: Optional[Tuple[int, int]],
    draw_all_classes: bool,
    target_classes: Iterable[str],
    max_draw_boxes: int,
    conf_threshold: float,
    show_lidar_angle_debug: bool,
    show_thermal_debug_boxes: bool,
) -> Tuple[int, int]:
    """缩放并绘制框，返回画框数和有效距离标签数。"""
    frame_height, frame_width = frame.shape[:2]
    default_source_width, default_source_height = source_size or (
        frame_width,
        frame_height,
    )
    target_class_set = {
        str(name).strip().lower()
        for name in target_classes
        if str(name).strip()
    }
    max_draw_boxes = max(0, int(max_draw_boxes))
    color = (0, 255, 0)
    drawn_count = 0
    distance_count = 0

    for detection in detections:
        if drawn_count >= max_draw_boxes:
            break

        bbox = detection.get("bbox")
        if bbox is None or len(bbox) != 4:
            continue

        if detection.get("bbox_format", "xyxy_pixel") != "xyxy_pixel":
            continue

        class_name = str(detection.get("class_name", "object"))
        confidence = float(detection.get("confidence", 0.0))
        if confidence < conf_threshold:
            continue
        if (
            not draw_all_classes
            and target_class_set
            and class_name.strip().lower() not in target_class_set
        ):
            continue

        source_width = int(
            detection.get("source_width", default_source_width)
        )
        source_height = int(
            detection.get("source_height", default_source_height)
        )
        if source_width <= 0 or source_height <= 0:
            continue

        # 检测框属于原始摄像头坐标系；frame 已 resize，必须分别缩放 X/Y。
        scale_x = frame_width / source_width
        scale_y = frame_height / source_height
        x1 = max(
            0,
            min(frame_width - 1, int(round(float(bbox[0]) * scale_x))),
        )
        y1 = max(
            0,
            min(frame_height - 1, int(round(float(bbox[1]) * scale_y))),
        )
        x2 = max(
            0,
            min(frame_width - 1, int(round(float(bbox[2]) * scale_x))),
        )
        y2 = max(
            0,
            min(frame_height - 1, int(round(float(bbox[3]) * scale_y))),
        )
        if x2 <= x1 or y2 <= y1:
            continue

        distance_label = str(
            detection.get("distance_label") or "Dist:N/A"
        )
        thermal_text = str(detection.get("thermal_status_text") or "NO")
        label = (
            f"{class_name} {confidence:.2f} | {distance_label} | "
            f"Thermal: {thermal_text}"
        )
        if show_thermal_debug_boxes:
            label += (
                f" | score={float(detection.get('thermal_person_score', 0.0) or 0.0):.2f}"
            )
        if detection.get("distance_valid"):
            distance_count += 1

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        (text_width, text_height), _ = cv2.getTextSize(
            label,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            1,
        )
        if y1 >= text_height + 10:
            label_top = y1 - text_height - 10
            label_bottom = y1
            text_y = y1 - 5
        else:
            label_top = y1
            label_bottom = min(frame_height - 1, y1 + text_height + 10)
            text_y = min(frame_height - 2, y1 + text_height + 5)
        cv2.rectangle(
            frame,
            (x1, label_top),
            (min(frame_width - 1, x1 + text_width + 8), label_bottom),
            color,
            -1,
        )
        cv2.putText(
            frame,
            label,
            (x1 + 4, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )
        drawn_count += 1

    return drawn_count, distance_count


def draw_demo_overlay(
    frame,
    status_info: Dict[str, Any],
    detections: Optional[Iterable[Dict[str, Any]]] = None,
    source_size: Optional[Tuple[int, int]] = None,
):
    """绘制真实检测框和一行紧凑状态文字，不绘制大面积底板。"""
    if frame is None:
        return frame

    fps = float(status_info.get("fps", 0.0))
    yolo_enabled = bool(status_info.get("yolo_enabled", False))
    yolo_ok = bool(status_info.get("yolo_ok", False))
    yolo_state = "OFF" if not yolo_enabled else "OK" if yolo_ok else "ERROR"
    lidar_enabled = bool(status_info.get("lidar_enabled", False))
    lidar_ok = bool(status_info.get("lidar_ok", False))
    lidar_state = "OFF" if not lidar_enabled else "OK" if lidar_ok else "ERROR"
    thermal_enabled = bool(
        status_info.get("thermal_overlay_enabled", False)
    )
    thermal_ok = bool(status_info.get("thermal_ok", False))
    thermal_state = "OK" if thermal_enabled and thermal_ok else "OFF"

    drawn_count = 0
    distance_count = 0
    if status_info.get("draw_yolo_boxes", True) and detections:
        drawn_count, distance_count = _draw_yolo_boxes(
            frame,
            detections,
            source_size,
            draw_all_classes=bool(
                status_info.get("draw_all_classes_debug", False)
            ),
            target_classes=status_info.get("yolo_target_classes", ["person"]),
            max_draw_boxes=int(status_info.get("max_draw_boxes", 5)),
            conf_threshold=float(
                status_info.get("draw_conf_threshold", 0.35)
            ),
            show_lidar_angle_debug=bool(
                status_info.get("show_lidar_angle_debug", False)
            ),
            show_thermal_debug_boxes=bool(
                status_info.get("show_thermal_debug_boxes", False)
            ),
        )

    # 供 MJPEG 服务统计“实际画出的框”，不会写回检测器状态。
    status_info["_drawn_boxes_count"] = drawn_count
    status_info["_distance_boxes_count"] = distance_count
    compact_status = (
        f"FPS {fps:.1f} | YOLO {yolo_state} | "
        f"DET {drawn_count} | LIDAR {lidar_state} | "
        f"THERMAL {thermal_state}"
    )
    _draw_text(
        frame,
        compact_status,
        (8, 18),
        color=(245, 245, 245),
        scale=0.42,
    )

    return frame
