#include <rclcpp/rclcpp.hpp>
#include <geometry_msgs/msg/twist.hpp>

#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <functional>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string>
#include <termios.h>
#include <thread>
#include <unistd.h>
#include <vector>

class ChassisDriverNode : public rclcpp::Node {
public:
    ChassisDriverNode()
        : Node("chassis_driver_node"),
          serial_fd_(-1),
          running_(false) {
        this->declare_parameter<std::string>("serial_port", selectDefaultSerialPort());
        this->declare_parameter<int>("baud_rate", 115200);
        this->declare_parameter<double>("wheel_base", 0.30);

        serial_port_ = this->get_parameter("serial_port").as_string();
        baud_rate_ = this->get_parameter("baud_rate").as_int();
        wheel_base_ = this->get_parameter("wheel_base").as_double();

        cmd_vel_sub_ = this->create_subscription<geometry_msgs::msg::Twist>(
            "/cmd_vel",
            rclcpp::QoS(rclcpp::KeepLast(10)),
            std::bind(&ChassisDriverNode::cmdVelCallback, this, std::placeholders::_1));

        if (!openSerialPort()) {
            RCLCPP_FATAL(
                this->get_logger(),
                "Failed to open chassis serial port %s. /cmd_vel will be ignored.",
                serial_port_.c_str());
            return;
        }

        running_ = true;
        read_thread_ = std::thread(&ChassisDriverNode::readLoop, this);

        RCLCPP_INFO(
            this->get_logger(),
            "Chassis driver started: port=%s, baud=%d, wheel_base=%.3f m",
            serial_port_.c_str(),
            baud_rate_,
            wheel_base_);
    }

    ~ChassisDriverNode() override {
        stopChassis();
        running_ = false;
        if (read_thread_.joinable()) {
            read_thread_.join();
        }
        if (serial_fd_ != -1) {
            close(serial_fd_);
            serial_fd_ = -1;
        }
    }

private:
    static constexpr std::size_t kFrameSize = 11;
    static constexpr std::size_t kPayloadEndIndex = 7;
    static constexpr std::size_t kChecksumIndex = 8;

    int serial_fd_;
    std::atomic<bool> running_;
    std::thread read_thread_;
    rclcpp::Subscription<geometry_msgs::msg::Twist>::SharedPtr cmd_vel_sub_;
    std::string serial_port_;
    int baud_rate_;
    double wheel_base_;

    static bool pathExists(const char *path) {
        return path != nullptr && access(path, F_OK) == 0;
    }

    static std::string selectDefaultSerialPort() {
        const char *env_port = std::getenv("CHASSIS_SERIAL_PORT");
        if (env_port != nullptr && env_port[0] != '\0') {
            return std::string(env_port);
        }

        const std::array<const char *, 3> candidates = {
            "/dev/serial/by-id/usb-1a86_USB_Serial-if00-port0",
            "/dev/ttyUSB0",
            "/dev/ttySTM32",
        };

        for (const char *candidate : candidates) {
            if (pathExists(candidate)) {
                return std::string(candidate);
            }
        }

        return "/dev/ttyUSB0";
    }

    static bool baudRateToTermios(int baud_rate, speed_t &speed) {
        switch (baud_rate) {
            case 9600:
                speed = B9600;
                return true;
            case 19200:
                speed = B19200;
                return true;
            case 38400:
                speed = B38400;
                return true;
            case 57600:
                speed = B57600;
                return true;
            case 115200:
                speed = B115200;
                return true;
            case 230400:
                speed = B230400;
                return true;
            default:
                return false;
        }
    }

    bool openSerialPort() {
        serial_fd_ = open(serial_port_.c_str(), O_RDWR | O_NOCTTY | O_NONBLOCK);
        if (serial_fd_ == -1) {
            RCLCPP_ERROR(
                this->get_logger(),
                "open(%s) failed: %s",
                serial_port_.c_str(),
                std::strerror(errno));
            return false;
        }

        termios options {};
        if (tcgetattr(serial_fd_, &options) != 0) {
            RCLCPP_ERROR(this->get_logger(), "tcgetattr failed: %s", std::strerror(errno));
            close(serial_fd_);
            serial_fd_ = -1;
            return false;
        }

        speed_t serial_speed {};
        if (!baudRateToTermios(baud_rate_, serial_speed)) {
            RCLCPP_ERROR(
                this->get_logger(),
                "Unsupported chassis baud_rate=%d. Supported: 9600, 19200, 38400, 57600, 115200, 230400.",
                baud_rate_);
            close(serial_fd_);
            serial_fd_ = -1;
            return false;
        }

        cfmakeraw(&options);
        cfsetispeed(&options, serial_speed);
        cfsetospeed(&options, serial_speed);
        options.c_cflag |= (CLOCAL | CREAD);
        options.c_cflag &= ~CSTOPB;
#ifdef CRTSCTS
        options.c_cflag &= ~CRTSCTS;
#endif
        options.c_cc[VMIN] = 0;
        options.c_cc[VTIME] = 0;

        tcflush(serial_fd_, TCIOFLUSH);
        if (tcsetattr(serial_fd_, TCSANOW, &options) != 0) {
            RCLCPP_ERROR(this->get_logger(), "tcsetattr failed: %s", std::strerror(errno));
            close(serial_fd_);
            serial_fd_ = -1;
            return false;
        }

        return true;
    }

    static int16_t metersPerSecondToMmps(double value) {
        const double mmps = value * 1000.0;
        const double min_value = static_cast<double>(std::numeric_limits<int16_t>::min());
        const double max_value = static_cast<double>(std::numeric_limits<int16_t>::max());

        if (mmps <= min_value) {
            return std::numeric_limits<int16_t>::min();
        }
        if (mmps >= max_value) {
            return std::numeric_limits<int16_t>::max();
        }
        return static_cast<int16_t>(std::lround(mmps));
    }

    void cmdVelCallback(const geometry_msgs::msg::Twist::SharedPtr msg) {
        if (serial_fd_ == -1) {
            RCLCPP_ERROR_THROTTLE(
                this->get_logger(),
                *this->get_clock(),
                1000,
                "Chassis serial port is not open; dropping /cmd_vel.");
            return;
        }

        const double linear_v = msg->linear.x;
        const double angular_w = msg->angular.z;
        const double left_mps = linear_v - (angular_w * wheel_base_ * 0.5);
        const double right_mps = linear_v + (angular_w * wheel_base_ * 0.5);

        sendVelocityCmd(
            metersPerSecondToMmps(left_mps),
            metersPerSecondToMmps(right_mps));
    }

    static void putInt16BigEndian(std::array<uint8_t, kFrameSize> &frame,
                                  std::size_t offset,
                                  int16_t value) {
        const uint16_t raw = static_cast<uint16_t>(value);
        frame[offset] = static_cast<uint8_t>((raw >> 8) & 0xFF);
        frame[offset + 1] = static_cast<uint8_t>(raw & 0xFF);
    }

    static int16_t readInt16BigEndian(const std::vector<uint8_t> &frame,
                                      std::size_t offset) {
        const uint16_t raw =
            (static_cast<uint16_t>(frame[offset]) << 8) |
            static_cast<uint16_t>(frame[offset + 1]);
        return static_cast<int16_t>(raw);
    }

    static uint8_t checksumByte2To7(const std::array<uint8_t, kFrameSize> &frame) {
        uint16_t sum = 0;
        for (std::size_t i = 2; i <= kPayloadEndIndex; ++i) {
            sum = static_cast<uint16_t>(sum + frame[i]);
        }
        return static_cast<uint8_t>(sum & 0xFF);
    }

    static uint8_t checksumByte2To7(const std::vector<uint8_t> &frame) {
        uint16_t sum = 0;
        for (std::size_t i = 2; i <= kPayloadEndIndex; ++i) {
            sum = static_cast<uint16_t>(sum + frame[i]);
        }
        return static_cast<uint8_t>(sum & 0xFF);
    }

    static std::array<uint8_t, kFrameSize> buildVelocityFrame(int16_t left_mm,
                                                              int16_t right_mm) {
        std::array<uint8_t, kFrameSize> frame {};
        frame[0] = 0x55;
        frame[1] = 0xAA;
        frame[2] = 0x01;
        frame[3] = 0x04;
        putInt16BigEndian(frame, 4, left_mm);
        putInt16BigEndian(frame, 6, right_mm);
        frame[kChecksumIndex] = checksumByte2To7(frame);
        frame[9] = 0x0D;
        frame[10] = 0x0A;
        return frame;
    }

    static std::string frameToHex(const std::array<uint8_t, kFrameSize> &frame) {
        std::ostringstream oss;
        oss << std::uppercase << std::hex << std::setfill('0');
        for (std::size_t i = 0; i < frame.size(); ++i) {
            if (i != 0) {
                oss << ' ';
            }
            oss << std::setw(2) << static_cast<int>(frame[i]);
        }
        return oss.str();
    }

    bool writeAll(const std::array<uint8_t, kFrameSize> &frame) {
        std::size_t total_written = 0;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(50);

        while (total_written < frame.size()) {
            const ssize_t written = write(
                serial_fd_,
                frame.data() + total_written,
                frame.size() - total_written);

            if (written > 0) {
                total_written += static_cast<std::size_t>(written);
                continue;
            }

            if (written == -1 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) {
                if (std::chrono::steady_clock::now() >= deadline) {
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                continue;
            }

            RCLCPP_ERROR(
                this->get_logger(),
                "Serial write failed after %zu/%zu bytes: %s",
                total_written,
                frame.size(),
                std::strerror(errno));
            return false;
        }

        if (total_written != frame.size()) {
            RCLCPP_ERROR(
                this->get_logger(),
                "Serial write timeout after %zu/%zu bytes.",
                total_written,
                frame.size());
            return false;
        }

        return true;
    }

    void sendVelocityCmd(int16_t left_mm, int16_t right_mm) {
        const auto frame = buildVelocityFrame(left_mm, right_mm);
        const std::string frame_hex = frameToHex(frame);

        RCLCPP_WARN_THROTTLE(
            this->get_logger(),
            *this->get_clock(),
            1000,
            "[STM32_TX] %s | left=%d mm/s right=%d mm/s checksum=0x%02X",
            frame_hex.c_str(),
            left_mm,
            right_mm,
            frame[kChecksumIndex]);

        if (!writeAll(frame)) {
            return;
        }

        RCLCPP_INFO_THROTTLE(
            this->get_logger(),
            *this->get_clock(),
            1000,
            "Sent chassis velocity: left=%d mm/s right=%d mm/s",
            left_mm,
            right_mm);
    }

    void stopChassis() {
        if (serial_fd_ == -1) {
            return;
        }

        RCLCPP_WARN(this->get_logger(), "Stopping chassis before driver shutdown.");
        for (int i = 0; i < 3; ++i) {
            sendVelocityCmd(0, 0);
            tcdrain(serial_fd_);
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
    }

    void readLoop() {
        uint8_t buffer[256];
        std::vector<uint8_t> rx_buf;

        while (rclcpp::ok() && running_) {
            const ssize_t bytes_read = read(serial_fd_, buffer, sizeof(buffer));
            if (bytes_read > 0) {
                rx_buf.insert(rx_buf.end(), buffer, buffer + bytes_read);

                while (rx_buf.size() >= kFrameSize) {
                    if (rx_buf[0] != 0x55 || rx_buf[1] != 0xAA) {
                        rx_buf.erase(rx_buf.begin());
                        continue;
                    }

                    if (rx_buf[9] != 0x0D || rx_buf[10] != 0x0A) {
                        rx_buf.erase(rx_buf.begin());
                        continue;
                    }

                    if (rx_buf[kChecksumIndex] != checksumByte2To7(rx_buf)) {
                        RCLCPP_WARN_THROTTLE(
                            this->get_logger(),
                            *this->get_clock(),
                            1000,
                            "Dropped STM32 feedback frame with bad checksum.");
                        rx_buf.erase(rx_buf.begin(), rx_buf.begin() + kFrameSize);
                        continue;
                    }

                    if (rx_buf[2] == 0x02 && rx_buf[3] == 0x04) {
                        const int16_t left_fb = readInt16BigEndian(rx_buf, 4);
                        const int16_t right_fb = readInt16BigEndian(rx_buf, 6);
                        RCLCPP_DEBUG(
                            this->get_logger(),
                            "STM32 feedback: left=%.3f m/s right=%.3f m/s",
                            static_cast<double>(left_fb) / 1000.0,
                            static_cast<double>(right_fb) / 1000.0);
                    }

                    rx_buf.erase(rx_buf.begin(), rx_buf.begin() + kFrameSize);
                }

                if (rx_buf.size() > 4 * kFrameSize) {
                    rx_buf.erase(rx_buf.begin(), rx_buf.end() - kFrameSize);
                }
            } else {
                if (bytes_read == -1 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) {
                    RCLCPP_ERROR_THROTTLE(
                        this->get_logger(),
                        *this->get_clock(),
                        1000,
                        "Serial read failed: %s",
                        std::strerror(errno));
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
        }
    }
};

int main(int argc, char **argv) {
    rclcpp::init(argc, argv);
    auto node = std::make_shared<ChassisDriverNode>();
    rclcpp::spin(node);
    node.reset();
    rclcpp::shutdown();
    return 0;
}
