#include "servo_pca9685.hpp"

#include <fcntl.h>
#include <linux/i2c-dev.h>
#include <sys/ioctl.h>
#include <unistd.h>

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {
constexpr int kMode1    = 0x00;
constexpr int kPrescale = 0xFE;
constexpr int kLed0OnL  = 0x06;
constexpr int kOscHz    = 25000000;
constexpr int kPwmHz    = 50;
}

PCA9685Servo::~PCA9685Servo()
{
    close();
}

bool PCA9685Servo::init(const char* dev, int addr)
{
    fd_ = open(dev, O_RDWR);
    if (fd_ < 0) {
        fprintf(stderr, "[servo] open %s 失败: %s\n", dev, strerror(errno));
        return false;
    }
    if (ioctl(fd_, I2C_SLAVE, addr) < 0) {
        fprintf(stderr, "[servo] ioctl I2C_SLAVE 0x%02X 失败: %s\n", addr, strerror(errno));
        close();
        return false;
    }

    // 先读一次 MODE1：能读到说明芯片在总线上应答了
    const int before = readReg(kMode1);
    if (before < 0) {
        fprintf(stderr, "[servo] PCA9685 在 %s 地址 0x%02X 无应答: %s\n",
                dev, addr, strerror(errno));
        fprintf(stderr, "[servo] 检查：VCC 3.3V/5V 与 GND 是否供电、"
                        "SDA->GPIO2(3脚) SCL->GPIO3(5脚) 是否接反、"
                        "Hailo 扩展板是否占用了 40pin 排针\n");
        close();
        return false;
    }

    // EXTCLK(bit6) 是粘滞位：一旦被置 1，写 0 清不掉，只能断电复位。
    // 它一旦被置位，芯片改用外部时钟（没接就没有 PWM）→ 舵机会一直响但不动。
    if (before & 0x40) {
        fprintf(stderr, "[servo] !!! MODE1=0x%02X 的 EXTCLK 位被置位了（粘滞位，写 0 无效）\n", before);
        fprintf(stderr, "[servo] !!! PCA9685 现在用外部时钟，内部振荡器停 → 没有 PWM 输出\n");
        fprintf(stderr, "[servo] !!! 请给 PCA9685 断电再上电（或重启板子）后重新运行本程序\n");
    }

    // ---- 唤醒并配置 50Hz ----
    // 注意：PCA9685 上电默认 MODE1=0x11，bit4(SLEEP)=1 表示休眠，此时不输出 PWM。
    // 所以这里不能依赖读到的 old 值来"唤醒"，必须显式把 SLEEP 位清 0。
    writeReg(kMode1, 0x00);                 // 先退出休眠（清 SLEEP / RESTART）
    usleep(1000);
    writeReg(kMode1, 0x10);                 // 进入休眠，准备写 PRESCALE
    writeReg(kPrescale, (int)(kOscHz / (4096.0 * kPwmHz) - 1 + 0.5));   // 50 Hz -> 121
    usleep(5000);
    writeReg(kMode1, 0x00);                 // 再次唤醒（SLEEP=0）
    usleep(5000);
    writeReg(kMode1, 0xA1);                 // RESTART=1 | AI=1 | ALLCALL=1，SLEEP=0
    usleep(5000);

    // 确认一下确实醒了
    const int after = readReg(kMode1);
    if (after >= 0 && (after & 0x10)) {
        // 还睡着，再补一次
        writeReg(kMode1, (after & 0x7F) & ~0x10);
        usleep(5000);
        writeReg(kMode1, ((after & 0x7F) & ~0x10) | 0xA1);
        usleep(5000);
    }

    printf("[servo] PCA9685 OK (MODE1 before=0x%02X after=0x%02X)\n",
           before, readReg(kMode1));
    return true;
}

void PCA9685Servo::close()
{
    if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
}

void PCA9685Servo::writeReg(int reg, int val)
{
    if (fd_ < 0) return;
    uint8_t buf[2] = { (uint8_t)reg, (uint8_t)val };
    (void)!write(fd_, buf, 2);
    // 不每帧报错，init 里已经做过应答检查
}

int PCA9685Servo::readReg(int reg)
{
    if (fd_ < 0) return -1;
    // 这块板子的 I2C 读偶尔会失败，重试几次更稳
    for (int i = 0; i < 5; ++i) {
        uint8_t r = (uint8_t)reg;
        uint8_t v = 0;
        if (write(fd_, &r, 1) == 1 && read(fd_, &v, 1) == 1) return (int)v;
        usleep(1000);
    }
    return -1;
}

void PCA9685Servo::setPWM(int ch, int off)
{
    const int b = kLed0OnL + ch * 4;
    writeReg(b, 0);
    writeReg(b + 1, 0);
    writeReg(b + 2, off & 0xFF);
    writeReg(b + 3, (off >> 8) & 0x0F);
}

void PCA9685Servo::setAngle(int ch, float angle_deg)
{
    if (angle_deg < -90.f) angle_deg = -90.f;
    if (angle_deg >  90.f) angle_deg =  90.f;

    const float us = 1000.f + (angle_deg + 90.f) / 180.f * 1000.f;      // 1000..2000us
    const int off = (int)(us * 4096.f / 20000.f + 0.5f);                // 50Hz => 20ms 周期
    setPWM(ch, off);
}

void PCA9685Servo::disableAll()
{
    if (fd_ < 0) return;
    // 逐通道置 FULL_OFF（LEDn_OFF_H bit4=1）。
    // 这台板子上写 ALL_LED_OFF_H(0xFD) 读回不生效，所以按通道写。
    for (int ch = 0; ch < 16; ++ch) {
        const int b = kLed0OnL + ch * 4;
        writeReg(b, 0);
        writeReg(b + 1, 0);
        writeReg(b + 2, 0);
        writeReg(b + 3, 0x10);
    }
}
