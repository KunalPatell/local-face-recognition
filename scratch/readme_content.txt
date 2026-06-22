English | 简体中文


    
    
    
    
    
    
    
  
  
Ultralytics YOLOv8 is a cutting-edge, state-of-the-art (SOTA) model that builds upon the success of previous YOLO versions and introduces new features and improvements to further boost performance and flexibility. YOLOv8 is designed to be fast, accurate, and easy to use, making it an excellent choice for a wide range of object detection and tracking, instance segmentation, image classification and pose estimation tasks.
We hope that the resources here will help you get the most out of YOLOv8. Please browse the YOLOv8 Docs for details, raise an issue on GitHub for support, and join our Discord community for questions and discussions!
To request an Enterprise License please complete the form at Ultralytics Licensing.


  
    
  
  
    
  
  
    
  
  
    
  
  
    
  
  
    
  
  
    


Documentation
See below for a quickstart installation and usage example, and see the YOLOv8 Docs for full documentation on training, validation, prediction and deployment.

Install
Pip install the ultralytics package including all requirements in a Python&gt;=3.8 environment with PyTorch&gt;=1.7.
 
pip install ultralytics
For alternative installation methods including Conda, Docker, and Git, please refer to the Quickstart Guide.


Usage
CLI
YOLOv8 may be used directly in the Command Line Interface (CLI) with a yolo command:
yolo predict model=yolov8n.pt source='https://ultralytics.com/images/bus.jpg'
yolo can be used for a variety of tasks and modes and accepts additional arguments, i.e. imgsz=640. See the YOLOv8 CLI Docs for examples.
Python
YOLOv8 may also be used directly in a Python environment, and accepts the same arguments as in the CLI example above:
from ultralytics import YOLO

# Load a model
model = YOLO("yolov8n.yaml")  # build a new model from scratch
model = YOLO("yolov8n.pt")  # load a pretrained model (recommended for training)

# Use the model
model.train(data="coco128.yaml", epochs=3)  # train the model
metrics = model.val()  # evaluate model performance on the validation set
results = model("https://ultralytics.com/images/bus.jpg")  # predict on an image
path = model.export(format="onnx")  # export the model to ONNX format
Models download automatically from the latest Ultralytics release. See YOLOv8 Python Docs for more examples.

Models
YOLOv8 Detect, Segment and Pose models pretrained on the COCO dataset are available here, as well as YOLOv8 Classify models pretrained on the ImageNet dataset. Track mode is available for all Detect, Segment and Pose models.

All Models download automatically from the latest Ultralytics release on first use.
Detection
See Detection Docs for usage examples with these models.



Model
size(pixels)
mAPval50-95
SpeedCPU ONNX(ms)
SpeedA100 TensorRT(ms)
params(M)
FLOPs(B)




YOLOv8n
640
37.3
80.4
0.99
3.2
8.7


YOLOv8s
640
44.9
128.4
1.20
11.2
28.6


YOLOv8m
640
50.2
234.7
1.83
25.9
78.9


YOLOv8l
640
52.9
375.2
2.39
43.7
165.2


YOLOv8x
640
53.9
479.1
3.53
68.2
257.8




mAPval values are for single-model single-scale on COCO val2017 dataset.
Reproduce by yolo val detect data=coco.yaml device=0
Speed averaged over COCO val images using an Amazon EC2 P4d instance.
Reproduce by yolo val detect data=coco128.yaml batch=1 device=0|cpu


Segmentation
See Segmentation Docs for usage examples with these models.



Model
size(pixels)
mAPbox50-95
mAPmask50-95
SpeedCPU ONNX(ms)
SpeedA100 TensorRT(ms)
params(M)
FLOPs(B)




YOLOv8n-seg
640
36.7
30.5
96.1
1.21
3.4
12.6


YOLOv8s-seg
640
44.6
36.8
155.7
1.47
11.8
42.6


YOLOv8m-seg
640
49.9
40.8
317.0
2.18
27.3
110.2


YOLOv8l-seg
640
52.3
42.6
572.4
2.79
46.0
220.5


YOLOv8x-seg
640
53.4
43.4
712.1
4.02
71.8
344.1




mAPval values are for single-model single-scale on COCO val2017 dataset.
Reproduce by yolo val segment data=coco.yaml device=0
Speed averaged over COCO val images using an Amazon EC2 P4d instance.
Reproduce by yolo val segment data=coco128-seg.yaml batch=1 device=0|cpu


Classification
See Classification Docs for usage examples with these models.



Model
size(pixels)
acctop1
acctop5
SpeedCPU ONNX(ms)
SpeedA100 TensorRT(ms)
params(M)
FLOPs(B) at 640




YOLOv8n-cls
224
66.6
87.0
12.9
0.31
2.7
4.3


YOLOv8s-cls
224
72.3
91.1
23.4
0.35
6.4
13.5


YOLOv8m-cls
224
76.4
93.2
85.4
0.62
17.0
42.7


YOLOv8l-cls
224
78.0
94.1
163.0
0.87
37.5
99.7


YOLOv8x-cls
224
78.4
94.3
232.0
1.01
57.4
154.8




acc values are model accuracies on the ImageNet dataset validation set.
Reproduce by yolo val classify data=path/to/ImageNet device=0
Speed averaged over ImageNet val images using an Amazon EC2 P4d instance.
Reproduce by yolo val classify data=path/to/ImageNet batch=1 device=0|cpu


Pose
See Pose Docs for usage examples with these models.



Model
size(pixels)
mAPpose50-95
mAPpose50
SpeedCPU ONNX(ms)
SpeedA100 TensorRT(ms)
params(M)
FLOPs(B)




YOLOv8n-pose
640
50.4
80.1
131.8
1.18
3.3
9.2


YOLOv8s-pose
640
60.0
86.2
233.2
1.42
11.6
30.2


YOLOv8m-pose
640
65.0
88.8
456.3
2.00
26.4
81.0


YOLOv8l-pose
640
67.6
90.0
784.5
2.59
44.4
168.6


YOLOv8x-pose
640
69.2
90.2
1607.1
3.73
69.4
263.2


YOLOv8x-pose-p6
1280
71.6
91.2
4088.7
10.04
99.1
1066.4




mAPval values are for single-model single-scale on COCO Keypoints val2017
dataset.
Reproduce by yolo val pose data=coco-pose.yaml device=0
Speed averaged over COCO val images using an Amazon EC2 P4d instance.
Reproduce by yolo val pose data=coco8-pose.yaml batch=1 device=0|cpu


SegmentationPose
The model is a combination of person segmentation and pose, trained on the COCO dataset. As you know, the COCO dataset for the person class has 64115/56599 images for segmentation/pose in train, and 2693/2346 in validation. In addition, even on marked up images, the pose is marked only on people in the foreground, so for this task, the unmarked pose of people is replaced by 3 * 17 zeros. From here, boxing and segmentation metrics can be compared with other models by class person, but the pose metric does not match the pose task.
Dataset annotation has yolov8 format(label box pose segm), labels `label_idx x1 y1 x2 y2 xp1 xp1 vp1 xp2 xp2 vp2 ...(17*3keypoints) xs1 ys1 xs2 ys2 ...(N*2segm_points)`.
Trained 80 classes yolov8n-seg.pt by class person has mAPbox/seg=51.5/40.1 and trained yolov8n-seg.pt only on class person has mAPbox/seg=52.9/43.2, in the same time yolov8n-segpose.pt has mAPbox/seg=50.8/41.5, so segpose model is slightly weaker in accuracy, but I did not change the architecture of the model at all, I only merged the last layer of the model. Open to suggestions for improvement.
Example model usage(my case): if you have inference server like triton and several working modules with different requirements(boxes, pose, masks), you can infer frame 1 time and send results to all modules. This way we can have optimization of resource usage at the model level.



Model
size(pixels)
mAPbox50-95
mAPmask50-95
mAPpose50-95
params(M)
FLOPs(B)




YOLOv8n-segpose
640
50.8
41.5
23.2
3.5
13.1


YOLOv8s-segpose
640
56.5
46.6
28.4
12.3
44.2


YOLOv8m-segpose
640
62.3
52.0
36.3
27.8
112.3


YOLOv8l-segpose
640
-
-
-
46.8
223.9


YOLOv8x-segpose
640
64.9
54.6
37.1
73.1
349.5





mAPval values are for single-model single-scale on COCO val2017 dataset.
Reproduce by python3 segment_pose.py --mode=val --weights=yolov8m-segpose.pt --model=m


Train
Reproduce by python3 segment_pose.py --mode=train --weights=yolov8m-seg.pt --model=m


Export
Reproduce by python3 segment_pose.py --mode=export --weights=yolov8m-segpose.pt --model=m


Export triton postprocess
Reproduce by python3 triton/export/segment_pose/export_yolov8_segpose_postprocessing_to_torchscipt.py --path_onnx_file=yolov8m-segpose.onnx


Inference triton without torch
Reproduce by python3 triton/deploy/client_example_segpose.py


Predict image
Reproduce by python3 segment_pose.py --mode=predict --weights=yolov8m-segpose.pt --model=m --images ultralytics/assets/bus.jpg --images ultralytics/assets/zidane.jpg



Integrations






  
    
  
  
    
  
  
    
  
  
    




Roboflow
ClearML ⭐ NEW
Comet ⭐ NEW
Neural Magic ⭐ NEW




Label and export your custom datasets directly to YOLOv8 for training with Roboflow
Automatically track, visualize and even remotely train YOLOv8 using ClearML (open-source!)
Free forever, Comet lets you save YOLOv8 models, resume training, and interactively visualize and debug predictions
Run YOLOv8 inference up to 6x faster with Neural Magic DeepSparse



Ultralytics HUB
Experience seamless AI with Ultralytics HUB ⭐, the all-in-one solution for data visualization, YOLOv5 and YOLOv8 🚀 model training and deployment, without any coding. Transform images into actionable insights and bring your AI visions to life with ease using our cutting-edge platform and user-friendly Ultralytics App. Start your journey for Free now!


Contribute
We love your input! YOLOv5 and YOLOv8 would not be possible without help from our community. Please see our Contributing Guide to get started, and fill out our Survey to send us feedback on your experience. Thank you 🙏 to all our contributors!



License
YOLOv8 is available under two different licenses:

AGPL-3.0 License: See LICENSE file for details.
Enterprise License: Provides greater flexibility for commercial product development without the open-source requirements of AGPL-3.0. Typical use cases are embedding Ultralytics software and AI models in commercial products and applications. Request an Enterprise License at Ultralytics Licensing.

Contact
For YOLOv8 bug reports and feature requests please visit GitHub Issues, and join our Discord community for questions and discussions!