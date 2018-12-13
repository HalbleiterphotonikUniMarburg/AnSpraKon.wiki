## Project structure
Introspection is used to make the devicespecific logic modularized.
Each processing step uses getattr() to run the function corresponding to the device id argument given.
So in order to add a new device, you just have to provide a function for each processing step.
The steps you have to care about are:
```
ansprakon.preprocess_image() --> imagepreprocessor.py, basic preprocessing for the whole image
ansprakon.cut_rois() --> roi_cutter.py, cut ocr_rois and feat_rois and if necessary do specific preprocessing
ansprakon.detect_feat() --> feat_detector.py, detect if a feature is present
ansprakon.run_ssocr() --> ssocr.py, run ssocr with the option defined
ansprakon.process_result() --> format the values in a way they are nice to read out loud
```

## Naming convention
The device id is always the last part of the function name.
```
FILE                     FUNCTIONNAME
imagepreprocessor.py --> image_device_XX
roi_cutter.py        --> roi_device_XX
feat_detector.py     --> feat_detect_device_XX
ssocr.py             --> ssocr_device_XX
result_processor.py  --> process_results_device_XX
```
# Adding a device
This is a walkthrough of adding a device, with examples from the device 3 (NONAME indoor/outdoor thermometer).

I advice that you use a picture from the the webcam to get the coordinates of the rois. You can use **select_roi_gui.py** from the **dev/** folder to do that with, at least minimum, convenience. Also have a look a at the other snippets in the **dev/** folder, they proved useful for me while testing/adding/debugging devices.

## adding the image_device_XX function to imagepreprocessor.py
The first step is to add the preprocessing function to **imagepreprocessor.py**
```python
def image_device_4(img):
    """
NONAME indoor/outdoor thermometer
    :param img:
    """

    frame = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ret, thresh1 = cv2.threshold(frame, 145, 255, cv2.ADAPTIVE_THRESH_MEAN_C)
    flip_180 = cv2.rotate(thresh1, cv2.ROTATE_180)

 return flip_180
```
As you can see, there is no fancy magic in place here. We just convert to grey and create a threshold of the image, then we flip it so we compensate the camera mounting angle.  

## adding the roi_device_XX function to roi_cutter.py 
Now is the time to cut out the different [r]egions[o]f[i]nterest and devide them into ocr_rois, which will be piped to ssocr, and also feat_rois which will be processed by feat_detector.py.
Now is also the time to do processing as needed per roi.
```python
def roi_device_4(img):
    """
NONAME indoor/outdoor thermometer
    :param img:
    :return:
    """
    # ocr
    indoor_temp = img[32:245, 117:517].copy()
    outdoor_temp = img[260:480, 97:517].copy()

    # feat
    indoor_indicator = img[28:73, 522:570].copy()
    outdoor_indicator = img[258:301, 516:588].copy()
    max_indicator = img[28:72, 24:111].copy()
    min_indicator = img[256:303, 18:101].copy()

    # cv2.imshow("img", img)
    # cv2.imshow("indoor_temp", indoor_temp)
    # cv2.imshow("outdoor_temp", outdoor_temp)

    indoor_temp_pts1 = np.float32([[31, 5], [394, 6], [5, 205], [371, 208]])
    indoor_temp_pts2 = np.float32([[0, 0], [400, 0], [0, 212], [400, 212]])
    indoor_temp_m = cv2.getPerspectiveTransform(indoor_temp_pts1, indoor_temp_pts2)
    indoor_temp_dst = cv2.warpPerspective(indoor_temp, indoor_temp_m, (400, 212))

    outdoor_temp_pts1 = np.float32([[31, 5], [415, 6], [5, 205], [395, 208]])
    outdoor_temp_pts2 = np.float32([[0, 0], [420, 0], [0, 220], [420, 220]])
    outdoor_temp__m = cv2.getPerspectiveTransform(outdoor_temp_pts1, outdoor_temp_pts2)
    outdoor_temp_dst = cv2.warpPerspective(outdoor_temp, outdoor_temp__m, (420, 220))

    # cv2.imshow("indoor warp", indoor_temp_dst)
    # cv2.imshow("outdoor warp", outdoor_temp_dst)

    border_size = 10

    indoor_warped_bordered = cv2.copyMakeBorder(indoor_temp_dst, top=border_size, bottom=border_size, left=border_size,
                                                right=border_size,
                                                borderType=cv2.BORDER_CONSTANT, value=[255, 255, ])
    # cv2.imshow("bordered warp indoor", indoor_warped_bordered)

    outdoor_warped_bordered = cv2.copyMakeBorder(outdoor_temp_dst, top=border_size, bottom=border_size,
                                                 left=border_size,
                                                 right=border_size,
                                                 borderType=cv2.BORDER_CONSTANT, value=[255, 255, ])
    # cv2.imshow("bordered warp outdoor", outdoor_warped_bordered)

    kernel_2 = np.ones((3, 3), np.uint8)
    indoor_warped_bordered_dilated = cv2.dilate(indoor_warped_bordered, kernel_2, iterations=1)
    outdoor_warped_bordered_dilated = cv2.dilate(outdoor_warped_bordered, kernel_2, iterations=1)

    # cv2.imshow("bordered warp indoor dil", indoor_warped_bordered_dilated)
    # cv2.imshow("bordered warp outdoor dil", outdoor_warped_bordered_dilated)

    # cv2.waitKey(1)

    ocr_rois = [indoor_warped_bordered_dilated.copy(), outdoor_warped_bordered_dilated.copy()]
    feat_rois = [indoor_indicator, outdoor_indicator, min_indicator, max_indicator]

    return [ocr_rois, feat_rois]
```
Here we define our our ROIs with numpy array slicing. Then we transform the image, because we don't want the numbers to be italic. Also we put a border around the warped ROI, this also makes it better to read for SSOCR.
Finally we put our cut out rois into an array ocr_rois or feat_rois. 

## adding the ssocr_device_XX function to ssocr.py 
This here just holds an array with the desired flags for sscor.
```python
def ssocr_device_4(rois):
    """
NONAME indoor/outdoor thermometer
    :param rois:
    :return: call of call_ssocr with the ssocr arguments matching the device
    """
    device_ssocr_args = [
        "-d", "-1",
        "-i", "1",
        "-n", "2",
        "-C"

    ]
```

## adding the process_results_device_XX function to result_processor.py
Here we do just formatting work, e.g. we take our results and pack it into nice to read sentences and/or we decide what kind of feedback to read out depending on the result.
```python
def process_results_device_4(rois_processed):
    """
NONAME indoor/outdoor thermometer
    :param rois_processed:
    :return:
    """
    temp_result_pattern = re.compile("\d?\d\d")

    indoor_temp_result = temp_result_pattern.search(rois_processed[0][0].rstrip())
    outdoor_temp_result = temp_result_pattern.search(rois_processed[0][1].rstrip())
    print(rois_processed[0][0], rois_processed[0][1])

    if indoor_temp_result is not None and outdoor_temp_result is not None:
        regex_indoor_temp_result = temp_result_pattern.search(rois_processed[0][0]).group(0)
        regex_outdoor_temp_result = temp_result_pattern.search(rois_processed[0][1]).group(0)
        print(regex_indoor_temp_result)
        print(regex_outdoor_temp_result)

        rois_processed[0][0] = regex_indoor_temp_result[:-1] + "." + regex_indoor_temp_result[-1] + "°C"
        rois_processed[0][1] = regex_outdoor_temp_result[:-1] + "." + regex_outdoor_temp_result[-1] + "°C"

    else:
        results_processed = None
        return results_processed
        print("Dropping bad result.")

    if rois_processed[1][0] and rois_processed[1][1] and not rois_processed[1][2] and not rois_processed[1][3]:
        rois_processed[0][0] += " Innentemperatur."
        rois_processed[0][1] += " Außentemperatur."

    if rois_processed[1][0] and not rois_processed[1][1] and rois_processed[1][2] and rois_processed[1][3]:
        rois_processed[0][0] += " Maximal Innentemperatur."
        rois_processed[0][1] += " Minimal Innentemperatur."

    if not rois_processed[1][0] and rois_processed[1][1] and rois_processed[1][2] and rois_processed[1][3]:
        rois_processed[0][0] += " Maximal Außentemperatur."
        rois_processed[0][1] += " Minimal Außentemperatur."

    results_processed = rois_processed[0][0] + " " + rois_processed[0][1]

    return results_processed
``` 
