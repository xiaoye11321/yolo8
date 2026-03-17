import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO('yolov8s.yaml')
    # 如何切换模型版本, 上面的yaml文件可以改为 yolov8s.yaml 就是使用的v8s,
    # 类似某个改进的yaml文件名称为yolov8-XXX.yaml 那么如果想使用其它版本就把上面的名称改为yolov8L-XXX.yaml即可（改的是上面YOLO中间的名字不是配置文件的）！

    # model.load('yolov8n.pt') # 是否加载预训练权重, 科研不建议大家加载否则很难提升精度

    model.train(
        data=r'/root/ultralytics/ultralytics/cfg/datasets/fruits.yaml',
        # 如果大家任务是其它的'ultralytics/cfg/default.yaml'找到这里修改task可以改成detect, segment, classify, pose
        cache=True,
        imgsz=640,
        epochs=100,
        single_cls=False,  # 是否是单类别检测
        batch=80,
        close_mosaic=50,
        workers=4,
        device='0',
        optimizer='SGD', # using SGD
        # resume='runs/train/exp21/weights/last.pt', # 如过想继续训练就设置last.pt的地址
        amp=True,  # 如果出现训练损失为Nan可以关闭amp
        project='runs/train',
        name='exp',
    )