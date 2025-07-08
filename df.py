import smbus2
import time

I2C_BUS = 1  # Jetson Nano의 I2C 버스 번호
I2C_ADDR = 0x50  # Arduino의 I2C 주소
bus = smbus2.SMBus(I2C_BUS)

def send_signal():
    try:
        bus.write_byte(I2C_ADDR, 1)  # Arduino로 신호 전송
        print(f"Sent I2C command: 1 to address {I2C_ADDR}")
    except Exception as e:
        print(f"Error sending I2C command: {e}")

if __name__ == "__main__":
    while True:
        input("Press Enter to send signal to Arduino...")
        send_signal()
        time.sleep(1)
