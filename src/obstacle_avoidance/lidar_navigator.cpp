#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/laser_scan.hpp>
#include <geometry_msgs/msg/twist.hpp>

#include <cmath>
#include <limits>

namespace {
constexpr float kForwardVelocity = 0.30f;
constexpr float kCriticalDistance = 0.50f;
constexpr float kBufferDistance = 1.00f;
constexpr float kTurnSpeed = 0.50f;
constexpr int kControlFrequencyHz = 10;
constexpr float kFrontFovRad = 3.14159265358979323846f;
constexpr double kScanWatchdogTimeoutSec = 0.50;
constexpr float kPi = 3.14159265358979323846f;
constexpr float kCenterFovDeg = 50.0f;
constexpr double kAvoidLockTimeSec = 1.50;
constexpr double kReleaseDistance = 0.80;
constexpr double kSideNudgeDistance = 0.50;
constexpr double kSideNudgeTurnSpeed = 0.20;
}  // namespace

class LidarNavigator : public rclcpp::Node {
public:
    LidarNavigator()
        : rclcpp::Node("lidar_navigator") {
        this->declare_parameter<double>("forward_velocity", kForwardVelocity);
        this->declare_parameter<double>("critical_distance", kCriticalDistance);
        this->declare_parameter<double>("buffer_distance", kBufferDistance);
        this->declare_parameter<double>("turn_speed", kTurnSpeed);
        this->declare_parameter<double>("front_fov_deg", 180.0);
        this->declare_parameter<double>("center_fov_deg", kCenterFovDeg);
        this->declare_parameter<double>("avoid_lock_time_sec", kAvoidLockTimeSec);
        this->declare_parameter<double>("release_distance", kReleaseDistance);
        this->declare_parameter<double>("side_nudge_distance", kSideNudgeDistance);
        this->declare_parameter<double>("side_nudge_turn_speed", kSideNudgeTurnSpeed);
        this->declare_parameter<double>("scan_watchdog_timeout_sec", kScanWatchdogTimeoutSec);
        this->declare_parameter<int>("control_frequency_hz", kControlFrequencyHz);

        forward_velocity_ = this->get_parameter("forward_velocity").as_double();
        critical_distance_ = this->get_parameter("critical_distance").as_double();
        buffer_distance_ = this->get_parameter("buffer_distance").as_double();
        turn_speed_ = this->get_parameter("turn_speed").as_double();
        front_fov_rad_ = degreesToRadians(this->get_parameter("front_fov_deg").as_double());
        center_fov_rad_ = degreesToRadians(this->get_parameter("center_fov_deg").as_double());
        avoid_lock_time_sec_ = this->get_parameter("avoid_lock_time_sec").as_double();
        release_distance_ = this->get_parameter("release_distance").as_double();
        side_nudge_distance_ = this->get_parameter("side_nudge_distance").as_double();
        side_nudge_turn_speed_ = this->get_parameter("side_nudge_turn_speed").as_double();
        scan_watchdog_timeout_sec_ =
            this->get_parameter("scan_watchdog_timeout_sec").as_double();
        control_frequency_hz_ = this->get_parameter("control_frequency_hz").as_int();

        if (control_frequency_hz_ < 1) {
            RCLCPP_WARN(this->get_logger(), "control_frequency_hz < 1, using 1 Hz.");
            control_frequency_hz_ = 1;
        }
        if (buffer_distance_ <= critical_distance_) {
            RCLCPP_WARN(
                this->get_logger(),
                "buffer_distance <= critical_distance, forcing buffer_distance=critical+0.10 m.");
            buffer_distance_ = critical_distance_ + 0.10;
        }
        if (front_fov_rad_ <= 0.0f || front_fov_rad_ > 2.0f * kPi) {
            RCLCPP_WARN(this->get_logger(), "Invalid front_fov_deg, using 180 degrees.");
            front_fov_rad_ = kFrontFovRad;
        }
        if (center_fov_rad_ <= 0.0f || center_fov_rad_ > front_fov_rad_) {
            RCLCPP_WARN(this->get_logger(), "Invalid center_fov_deg, using 50 degrees.");
            center_fov_rad_ = degreesToRadians(kCenterFovDeg);
        }
        if (release_distance_ <= critical_distance_) {
            RCLCPP_WARN(
                this->get_logger(),
                "release_distance <= critical_distance, forcing release_distance=critical+0.30 m.");
            release_distance_ = critical_distance_ + 0.30;
        }

        last_scan_time_ = this->now();

        scan_subscriber_ = this->create_subscription<sensor_msgs::msg::LaserScan>(
            "/scan",
            rclcpp::SensorDataQoS(),
            [this](const sensor_msgs::msg::LaserScan::SharedPtr msg) {
                this->scanCallback(msg);
            });

        cmd_vel_publisher_ = this->create_publisher<geometry_msgs::msg::Twist>(
            "/cmd_vel",
            rclcpp::QoS(rclcpp::KeepLast(10)));

        control_timer_ = this->create_wall_timer(
            std::chrono::milliseconds(1000 / control_frequency_hz_),
            [this]() { this->controlCallback(); });

        RCLCPP_INFO(
            this->get_logger(),
            "LiDAR navigator started. v=%.2f m/s, critical=%.2f m, buffer=%.2f m, release=%.2f m, turn=%.2f rad/s, front_fov=%.1f deg, center_fov=%.1f deg, watchdog=%.2f s",
            forward_velocity_,
            critical_distance_,
            buffer_distance_,
            release_distance_,
            turn_speed_,
            radiansToDegrees(front_fov_rad_),
            radiansToDegrees(center_fov_rad_),
            scan_watchdog_timeout_sec_);
    }

    ~LidarNavigator() override {
        publishStop();
        RCLCPP_WARN(this->get_logger(), "Emergency stop published on navigator shutdown.");
    }

private:
    rclcpp::Subscription<sensor_msgs::msg::LaserScan>::SharedPtr scan_subscriber_;
    rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr cmd_vel_publisher_;
    rclcpp::TimerBase::SharedPtr control_timer_;

    rclcpp::Time last_scan_time_;
    bool scan_received_ = false;
    float nearest_distance_ = std::numeric_limits<float>::max();
    float nearest_angle_ = 0.0f;
    float center_distance_ = std::numeric_limits<float>::max();
    float center_angle_ = 0.0f;
    float left_clearance_ = std::numeric_limits<float>::max();
    float right_clearance_ = std::numeric_limits<float>::max();
    bool obstacle_detected_ = false;
    bool center_obstacle_detected_ = false;
    bool avoid_active_ = false;
    double avoid_turn_speed_ = 0.0;
    rclcpp::Time avoid_lock_until_;
    double forward_velocity_ = kForwardVelocity;
    double critical_distance_ = kCriticalDistance;
    double buffer_distance_ = kBufferDistance;
    double turn_speed_ = kTurnSpeed;
    float front_fov_rad_ = kFrontFovRad;
    float center_fov_rad_ = degreesToRadians(kCenterFovDeg);
    double avoid_lock_time_sec_ = kAvoidLockTimeSec;
    double release_distance_ = kReleaseDistance;
    double side_nudge_distance_ = kSideNudgeDistance;
    double side_nudge_turn_speed_ = kSideNudgeTurnSpeed;
    double scan_watchdog_timeout_sec_ = kScanWatchdogTimeoutSec;
    int control_frequency_hz_ = kControlFrequencyHz;

    static float degreesToRadians(double degrees) {
        return static_cast<float>(degrees * static_cast<double>(kPi) / 180.0);
    }

    static double radiansToDegrees(float radians) {
        return static_cast<double>(radians) * 180.0 / static_cast<double>(kPi);
    }

    static float normalizeAngle(float angle) {
        return std::atan2(std::sin(angle), std::cos(angle));
    }

    void publishStop() {
        auto cmd = geometry_msgs::msg::Twist();
        cmd.linear.x = 0.0;
        cmd.angular.z = 0.0;
        cmd_vel_publisher_->publish(cmd);
    }

    bool scanWatchdogExpired(const rclcpp::Time &now) const {
        if (!scan_received_) {
            return true;
        }
        return (now - last_scan_time_).seconds() > scan_watchdog_timeout_sec_;
    }

    bool centerBlocked() const {
        return center_obstacle_detected_ && center_distance_ < critical_distance_;
    }

    bool centerClearForRelease() const {
        return !center_obstacle_detected_ || center_distance_ >= release_distance_;
    }

    double chooseAvoidTurnSpeed() const {
        constexpr float kClearanceTieMargin = 0.08f;

        if (right_clearance_ > left_clearance_ + kClearanceTieMargin) {
            return turn_speed_;
        }
        if (left_clearance_ > right_clearance_ + kClearanceTieMargin) {
            return -turn_speed_;
        }
        return center_angle_ >= 0.0f ? turn_speed_ : -turn_speed_;
    }

    double chooseSideNudgeTurnSpeed() const {
        const bool left_close = left_clearance_ < side_nudge_distance_;
        const bool right_close = right_clearance_ < side_nudge_distance_;

        if (left_close && !right_close) {
            return side_nudge_turn_speed_;
        }
        if (right_close && !left_close) {
            return -side_nudge_turn_speed_;
        }
        return 0.0;
    }

    void scanCallback(const sensor_msgs::msg::LaserScan::SharedPtr scan_msg) {
        last_scan_time_ = this->now();
        scan_received_ = true;

        nearest_distance_ = std::numeric_limits<float>::max();
        nearest_angle_ = 0.0f;
        center_distance_ = std::numeric_limits<float>::max();
        center_angle_ = 0.0f;
        left_clearance_ = std::numeric_limits<float>::max();
        right_clearance_ = std::numeric_limits<float>::max();
        obstacle_detected_ = false;
        center_obstacle_detected_ = false;

        if (scan_msg->ranges.empty()) {
            RCLCPP_WARN_THROTTLE(
                this->get_logger(),
                *this->get_clock(),
                1000,
                "Received empty /scan frame.");
            return;
        }

        const float half_front_fov = front_fov_rad_ * 0.5f;
        const float half_center_fov = center_fov_rad_ * 0.5f;

        for (std::size_t i = 0; i < scan_msg->ranges.size(); ++i) {
            const float range = scan_msg->ranges[i];
            if (!std::isfinite(range) ||
                range < scan_msg->range_min ||
                range > scan_msg->range_max) {
                continue;
            }

            const float raw_angle =
                scan_msg->angle_min + static_cast<float>(i) * scan_msg->angle_increment;
            const float angle = normalizeAngle(raw_angle);

            if (std::fabs(angle) > half_front_fov) {
                continue;
            }

            if (angle >= 0.0f && range < left_clearance_) {
                left_clearance_ = range;
            } else if (angle < 0.0f && range < right_clearance_) {
                right_clearance_ = range;
            }

            if (range < nearest_distance_) {
                nearest_distance_ = range;
                nearest_angle_ = angle;
                obstacle_detected_ = true;
            }

            if (std::fabs(angle) <= half_center_fov && range < center_distance_) {
                center_distance_ = range;
                center_angle_ = angle;
                center_obstacle_detected_ = true;
            }
        }

        RCLCPP_INFO_THROTTLE(
            this->get_logger(),
            *this->get_clock(),
            1000,
            "[SCAN] points=%zu nearest_front=%s%.2f m angle=%.2f rad center=%s%.2f m left=%.2f m right=%.2f m",
            scan_msg->ranges.size(),
            obstacle_detected_ ? "" : "none, reporting ",
            obstacle_detected_ ? nearest_distance_ : static_cast<float>(buffer_distance_),
            nearest_angle_,
            center_obstacle_detected_ ? "" : "none, reporting ",
            center_obstacle_detected_ ? center_distance_ : static_cast<float>(buffer_distance_),
            left_clearance_,
            right_clearance_);
    }

    void controlCallback() {
        const rclcpp::Time now = this->now();
        if (scanWatchdogExpired(now)) {
            publishStop();
            const double age = scan_received_ ? (now - last_scan_time_).seconds() : -1.0;
            RCLCPP_FATAL_THROTTLE(
                this->get_logger(),
                *this->get_clock(),
                1000,
                "[FATAL] /scan watchdog timeout: last_scan_age=%.3f s, emergency stop sent.",
                age);
            return;
        }

        auto cmd = geometry_msgs::msg::Twist();

        if (avoid_active_) {
            const bool lock_active = now < avoid_lock_until_;
            if (!centerClearForRelease() || lock_active) {
                cmd.linear.x = 0.0;
                cmd.angular.z = avoid_turn_speed_;
                RCLCPP_WARN_THROTTLE(
                    this->get_logger(),
                    *this->get_clock(),
                    1000,
                    "[AVOID_LOCK] center=%.2f m, turn=%.2f rad/s, lock_active=%s",
                    center_obstacle_detected_ ? center_distance_ : static_cast<float>(release_distance_),
                    cmd.angular.z,
                    lock_active ? "true" : "false");
                cmd_vel_publisher_->publish(cmd);
                return;
            }

            avoid_active_ = false;
            RCLCPP_INFO(
                this->get_logger(),
                "[AVOID_RELEASE] center clear: %.2f m",
                center_obstacle_detected_ ? center_distance_ : static_cast<float>(release_distance_));
        }

        if (centerBlocked()) {
            avoid_active_ = true;
            avoid_turn_speed_ = chooseAvoidTurnSpeed();
            avoid_lock_until_ =
                now + rclcpp::Duration::from_seconds(avoid_lock_time_sec_);
            cmd.linear.x = 0.0;
            cmd.angular.z = avoid_turn_speed_;
            RCLCPP_WARN(
                this->get_logger(),
                "[AVOID_START] center=%.2f m angle=%.2f rad, left=%.2f m right=%.2f m, locked_turn=%.2f rad/s",
                center_distance_,
                center_angle_,
                left_clearance_,
                right_clearance_,
                cmd.angular.z);
        } else if (!center_obstacle_detected_ || center_distance_ >= buffer_distance_) {
            const double nudge_turn = chooseSideNudgeTurnSpeed();
            cmd.linear.x = forward_velocity_;
            cmd.angular.z = nudge_turn;
            RCLCPP_INFO_THROTTLE(
                this->get_logger(),
                *this->get_clock(),
                1000,
                "[CRUISE] %.2f m/s, center=%.2f m, side_nudge=%.2f",
                forward_velocity_,
                center_obstacle_detected_ ? center_distance_ : static_cast<float>(buffer_distance_),
                nudge_turn);
        } else {
            const double scale =
                (static_cast<double>(center_distance_) - critical_distance_) /
                (buffer_distance_ - critical_distance_);
            cmd.linear.x = forward_velocity_ * scale;
            cmd.angular.z = chooseSideNudgeTurnSpeed();
            RCLCPP_WARN_THROTTLE(
                this->get_logger(),
                *this->get_clock(),
                1000,
                "[BUFFER] slow down: %.2f m/s, center=%.2f m, scale=%.2f, side_nudge=%.2f",
                cmd.linear.x,
                center_distance_,
                scale,
                cmd.angular.z);
        }

        cmd_vel_publisher_->publish(cmd);
    }
};

int main(int argc, char **argv) {
    rclcpp::init(argc, argv);
    auto node = std::make_shared<LidarNavigator>();
    rclcpp::spin(node);
    node.reset();
    rclcpp::shutdown();
    return 0;
}
