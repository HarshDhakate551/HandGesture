import cv2                    # Used for webcam use
from cvzone.HandTrackingModule import HandDetector
import numpy as np
import math
import  time

cap = cv2.VideoCapture(0)     # 0 is id number for webcam
detector = HandDetector(maxHands=2)  # used to tellammount of hands in window

offset = 30
imagesize = 300

# Data collection occurs in foler data where A,B,C,... 
# folders each having testing data needs to be created
folder = "Data_images/harsh"
counter = 0

while True:
    success, img = cap.read()
    hands, img = detector.findHands(img) # helps identify hand and it's from which image
    if hands:
        hands = hands[0]
        x, y, w, h = hands['bbox'] # get x,y,w,h of the hand's bounding box (coordidnate data of hand)

        image_defined = np.ones((imagesize,imagesize,3), np.uint8)*255 # creating a matrixof image size for defined images with white background
        imgCrop = img[y-offset:y + h+offset , x-offset:x + w+offset ] # new image's window's  but with offset so that the images is having whole hand and no corners missed

        imgCropShape = imgCrop.shape


        aspectRation = h/w # ratio > 1 : height greater else width greater
        # we do the image strecthing either width or height for images captured byimage crop
        if aspectRation>1:
            k = imagesize/h
            wCal = math.ceil(k*w)
            imageResize = cv2.resize(imgCrop,(wCal,imagesize))
            imageResizeShape = imageResize.shape
            wGap = math.ceil((imagesize - wCal)/2) #used to center the cropped image
            image_defined[:, wGap: wCal + wGap] = imageResize

        else:
            k = imagesize/w
            hCal = math.ceil(k * h)
            imageResize = cv2.resize(imgCrop, (imagesize , hCal))
            imageResizeShape = imageResize.shape
            hGap = math.ceil((imagesize - hCal) / 2)
            image_defined[hGap: hCal + hGap, :] = imageResize

        cv2.imshow("ImageCroped", imgCrop) # used to create Window of images
        cv2.imshow("Imagedefined",image_defined)

    cv2.imshow("Image", img)
    key = cv2.waitKey(1) # delayof 1ms between images

    if key == ord("s"):
        counter +=1
        cv2.imwrite(f'{folder}/Image_{time.time()}.jpg',image_defined)
        print(counter)

