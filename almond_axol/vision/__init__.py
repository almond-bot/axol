"""Fast vision for the agent and for scripts: colours, text and trained detectors.

Three finders, each on one camera image, each returning boxes and pixels in
that image (the agent's tools place them in 3D with the image's depth,
:mod:`almond_axol.agent.vision_tools`):

- :mod:`.color`: regions of a named colour (HSV ranges, no model).
- :mod:`.text`: words and lines of text (OCR), and the line that best
  matches a label (fuzzy, so OCR slips don't lose it).
- :mod:`.models`: OCR (PP-OCR through RapidOCR) and objects of trained
  classes (RF-DETR): the COCO checkpoint, or a model fine-tuned for a task,
  kept under :data:`~.models.MODELS_DIR`.

OCR and the detector are models. They run in their own process,
:mod:`.worker`, on the servo's GPU environment when the robot has one
(:mod:`almond_axol.servo.gpu_env`): serve itself never loads CUDA torch.
The colour finder is plain OpenCV and runs where it is called.
"""
