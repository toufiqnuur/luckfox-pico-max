#include <signal.h> 
#include "yolov5.h" 
 
// OpenCV 
#include "opencv2/highgui/highgui.hpp" 
#include "opencv2/imgproc/imgproc.hpp" 
 
// SPI LCD 
#include "common.h" 
#include "LCD_Driver.h" 
#include "GUI_Paint.h" 
 
extern UWORD *BlackImage; 
volatile sig_atomic_t stop_flag = 0; 
void handle_sigint(int sig) { stop_flag = 1; } 
 
void mapCoordinates(cv::Mat input, cv::Mat output, int *x, int *y) 
{ 
    float scaleX = (float)output.cols / input.cols; 
    float scaleY = (float)output.rows / input.rows; 
    *x = (int)((float)*x / scaleX); 
    *y = (int)((float)*y / scaleY); 
} 
 
// Main 
int main(int argc, char **argv) 
{ 
    if (argc != 2) 
    { 
        printf("%s <model_path>\n", argv[0]); 
        return -1; 
    } 
 
    const char *model_path = argv[1]; 
 
    int model_width = 640; 
    int model_height = 640; 
 
    int disp_width = 320; 
    int disp_height = 240; 
 
    DEV_LCD_IO_Init(); 
    if (DEV_SPIInit() != 0) 
    { 
        DEV_SPIExit(); 
        return -1; 
    } 
 
    uint8_t id = LCD_Read_Id(); 
    printf("LCD ID: 0x%02X\n", id); 
 
    LCD_Init(SCAN_DIR_DFT, 800); 
    Paint_CreatImage(); 
    Paint_Clear(WHITE); 
 
    DEV_HARDWARE_SPI_setSpeed(60 * 1000 * 1000); 
    LCD_BL_1; 
    LCD_Display(BlackImage); 
 
    rknn_app_context_t ctx; 
    object_detect_result_list od_results; 
    memset(&ctx, 0, sizeof(ctx)); 
 
    init_yolov5_model(model_path, &ctx); 
    init_post_process(); 
 
    cv::VideoCapture cap; 
    cap.set(cv::CAP_PROP_FRAME_WIDTH, disp_width); 
    cap.set(cv::CAP_PROP_FRAME_HEIGHT, disp_height); 
    cap.open(0); 
 
    if (!cap.isOpened()) 
    { 
        printf("Failed to open camera\n"); 
        return -1; 
    } 
 
    cv::Mat bgr(disp_height, disp_width, CV_8UC3); 
    cv::Mat model_input(model_height, model_width, CV_8UC3, ctx.input_mems[0]->virt_addr); 
 
    signal(SIGINT, handle_sigint); 
    while (!stop_flag) 
    { 
        cap >> bgr; 
        if (bgr.empty())
        { 
            printf("Empty frame\n"); 
            break; 
        } 
 
        cv::resize(bgr, model_input, cv::Size(model_width, model_height), 0, 0, cv::INTER_LINEAR); 
        inference_yolov5_model(&ctx, &od_results); 
 
        for (int i = 0; i < od_results.count; i++) 
        { 
            auto *det = &od_results.results[i]; 
 
            mapCoordinates(bgr, model_input, &det->box.left, &det->box.top); 
            mapCoordinates(bgr, model_input, &det->box.right, &det->box.bottom); 
 
            cv::rectangle( 
                bgr, 
                cv::Point(det->box.left, det->box.top), 
                cv::Point(det->box.right, det->box.bottom), 
                cv::Scalar(255, 0, 0), 1); 
 
            char text[32]; 
            sprintf(text, "%s %.1f%%", cls_to_name(det->cls_id), det->prop * 100); 
 
            cv::putText( 
                bgr, text, 
                cv::Point(det->box.left, det->box.top - 6), 
                cv::FONT_HERSHEY_SIMPLEX, 
                0.4, cv::Scalar(0, 0, 255), 1); 
        } 

        if (od_results.count > 0) {
            const char* global_msg = "FAIL";
            cv::Scalar global_color = cv::Scalar(0, 0, 255);
            cv::putText(bgr, global_msg, cv::Point(10, 30), 
                        cv::FONT_HERSHEY_DUPLEX, 0.7, global_color, 2);
        } else {
            const char* global_msg = "PASS";
            cv::Scalar global_color = cv::Scalar(0, 255, 0);
            cv::putText(bgr, global_msg, cv::Point(10, 30), 
                        cv::FONT_HERSHEY_DUPLEX, 0.7, global_color, 2);
        }
 
        cv::cvtColor(bgr, bgr, cv::COLOR_BGR2BGR565); 
        Paint_DrawImage((unsigned char *)bgr.data, 0, 0, disp_width, disp_height); 
        LCD_Display(BlackImage); 
    } 
 
    cap.release(); 
    DEV_SPIExit(); 
    LCD_BL_0; 
    deinit_post_process(); 
    release_yolov5_model(&ctx); 
    return 0; 
} 
