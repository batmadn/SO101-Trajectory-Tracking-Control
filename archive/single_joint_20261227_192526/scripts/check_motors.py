from scservo_sdk import PortHandler, COMM_SUCCESS
from scservo_sdk.sms_sts import sms_sts

port = PortHandler('/dev/ttyACM0')
packet = sms_sts(port)

if not port.openPort():
    raise RuntimeError("串口打开失败")

try:
    if not port.setBaudRate(1000000):
        raise RuntimeError("波特率设置失败")

    for motor_id in range(1, 7):

        model, result, error = packet.ping(motor_id)

        print(f"\n====== 舵机 {motor_id} ======")

        if result == COMM_SUCCESS:
            print("通信正常")
            print(f"型号：{model}")

            if error != 0:
                print(f"状态异常：{packet.getRxPacketError(error)}")
            else:
                print("状态正常")

            # 读取实时电压寄存器
            voltage, res, err = packet.read1ByteTxRx(motor_id, 62)

            if res == COMM_SUCCESS:
                print(f"当前电压：{voltage / 10:.1f} V")
                print(f"电压读取状态码：{err}")
            else:
                print("电压读取失败")

        else:
            print(packet.getTxRxResult(result))

finally:
    port.closePort()