#include <opencv2/opencv.hpp>
#include <sys/time.h>
#include <iostream>

using namespace cv;

int main()
{
    // ----- Open the video camera (from PiCapture starter code) -----
    std::string pipeline = "libcamerasrc"
        " ! video/x-raw, width=800, height=600" // camera needs to capture at a higher resolution
        " ! videoconvert"
        " ! videoscale"
        " ! video/x-raw, width=400, height=300" // can downsample the image after capturing
        " ! videoflip method=rotate-180" // remove this line if the image is upside-down
        " ! appsink drop=true max_buffers=2";
    VideoCapture cap(pipeline, CAP_GSTREAMER);
    if (!cap.isOpened()) {
        printf("Could not open camera.\n");
        return 1;
    }

    // ----- Create windows -----
    namedWindow("Camera", WINDOW_AUTOSIZE);
    namedWindow("Thresholded", WINDOW_AUTOSIZE);
    namedWindow("Control", WINDOW_AUTOSIZE);

    // ----- HSV threshold trackbars (from last week's code) -----
    int iLowH = 0,   iHighH = 179;
    int iLowS = 0,   iHighS = 255;
    int iLowV = 0,   iHighV = 255;

    createTrackbar("LowH",  "Control", &iLowH,  179); // Hue (0 - 179)
    createTrackbar("HighH", "Control", &iHighH, 179);
    createTrackbar("LowS",  "Control", &iLowS,  255); // Saturation (0 - 255)
    createTrackbar("HighS", "Control", &iHighS, 255);
    createTrackbar("LowV",  "Control", &iLowV,  255); // Value (0 - 255)
    createTrackbar("HighV", "Control", &iHighV, 255);

    // ----- Morphology (open/close) structuring element size slider -----
    int morphSize = 3; // radius of the structuring element
    createTrackbar("MorphSize", "Control", &morphSize, 20);

    Mat frame, hsv_img, thresh_img;

    // Frame-rate measurement (from PiCapture starter code)
    int frame_id = 0;
    timeval start, end;
    gettimeofday(&start, NULL);

    for (;;) {
        if (!cap.read(frame)) {
            printf("Could not read a frame.\n");
            break;
        }

        // ----- Colour thresholding -----
        cvtColor(frame, hsv_img, COLOR_BGR2HSV);
        inRange(hsv_img, Scalar(iLowH, iLowS, iLowV), Scalar(iHighH, iHighS, iHighV), thresh_img);

        // ----- Morphological open then close to clean up noise -----
        // Open removes small isolated specks, close fills small holes in the blob.
        int size = std::max(1, morphSize); // avoid a zero-sized kernel
        Mat structuringElement = getStructuringElement(
            MORPH_ELLIPSE, Size(2 * size + 1, 2 * size + 1));

        morphologyEx(thresh_img, thresh_img, MORPH_OPEN, structuringElement);
        morphologyEx(thresh_img, thresh_img, MORPH_CLOSE, structuringElement);

        // ----- Locate the object: compute centre of mass via image moments -----
        Moments m = moments(thresh_img, true);
        if (m.m00 > 0) {
            double cx = m.m10 / m.m00;
            double cy = m.m01 / m.m00;
            std::cout << "Centre of mass: (" << cx << ", " << cy << ")" << std::endl;
        } else {
            std::cout << "No object detected" << std::endl;
        }

        // ----- Display -----
        imshow("Camera", frame);
        imshow("Thresholded", thresh_img);
        waitKey(1);

        // ----- Frame-rate measurement -----
        frame_id++;
        if (frame_id >= 30) {
            gettimeofday(&end, NULL);
            double diff = end.tv_sec - start.tv_sec + (end.tv_usec - start.tv_usec) / 1000000.0;
            printf("30 frames in %f seconds = %f FPS\n", diff, 30 / diff);
            frame_id = 0;
            gettimeofday(&start, NULL);
        }
    }

    cap.release();
    return 0;
}
