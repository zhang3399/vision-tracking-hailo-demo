#ifndef SERVO_PCA9685_HPP
#define SERVO_PCA9685_HPP

// PCA9685 16 路 PWM，驱动 SG90（50Hz，0.5~2.5ms 对应 -90~+90 度）
class PCA9685Servo
{
public:
    PCA9685Servo() = default;
    ~PCA9685Servo();

    bool init(const char* dev = "/dev/i2c-1", int addr = 0x40);
    void close();

    // 角度 -90..+90 度（0 度对应 1.5ms）
    void setAngle(int ch, float angle_deg);

    // 关闭全部通道输出（程序退出时调用，避免舵机一直顶在极限位嗡嗡响）
    void disableAll();

private:
    void writeReg(int reg, int val);
    int  readReg(int reg);
    void setPWM(int ch, int off);

    int fd_ = -1;
};

#endif
