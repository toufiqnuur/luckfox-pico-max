#include <signal.h> 
 
#include "opencv2/highgui/highgui.hpp" 
#include "opencv2/imgproc/imgproc.hpp" 
#include "common.h" 

#include "common_utils.h"
#include "mobilenet.h" 
#include "file_utils.h" 
 
#define MODEL_WIDTH 224 
#define MODEL_HEIGHT 224 
 
#define DISP_WIDTH 320 
#define DISP_HEIGHT 240 
 
#include "LCD_Driver.h" 
#include "GUI_Paint.h" 
 
extern UWORD *BlackImage; 
 
#define BTN_A (59) 
 
volatile sig_atomic_t stop_flag = 0; 
void handle_sigint(int sig) { stop_flag = 1; } 
 
int main(int argc, char **argv) 
{ 
    if (argc != 3) 
    { 
        printf("%s <model_path> <label_path>\n", argv[0]); 
        return -1; 
    } 
 
    const char *model_path = argv[1]; 
    const char *label_path = argv[2]; 
 
    int line_count; 
    char **lines = read_lines_from_file(label_path, &line_count); 
    if (lines == NULL) 
    { 
        printf("read classes label file fail! path=%s\n", label_path); 
        return -1; 
    } 
 
    int ret; 
    rknn_app_context_t rknn_app_ctx; 
    memset(&rknn_app_ctx, 0, sizeof(rknn_app_context_t)); 
 
    ret = init_mobilenet_model(model_path, &rknn_app_ctx); 
    if (ret != 0) 
    { 
        printf("init_mobilenet_model fail! ret=%d model_path=%s\n", ret, model_path); 
        return -1; 
    } 
 
    DEV_GPIO_Mode(BTN_A, GPIO_IN); 
 
    const char *device_path = "/dev/spidev0.0"; 
    if (access(device_path, F_OK) != 0) 
    { 
        printf("SPI device %s not found\n", device_path); 
        return -1; 
    } 
 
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
 
    cv::VideoCapture cap; 
    cap.set(cv::CAP_PROP_FRAME_WIDTH, DISP_WIDTH); 
    cap.set(cv::CAP_PROP_FRAME_HEIGHT, DISP_HEIGHT); 
    cap.open(0); 
 
    if (!cap.isOpened()) 
    {
                printf("Failed to open camera\n"); 
        return -1; 
    } 
 
    cv::Mat img_capture(DISP_HEIGHT, DISP_WIDTH, CV_8UC3); // captured from camera, in BGR888 format 
    cv::Mat img_display(DISP_HEIGHT, DISP_WIDTH, CV_8UC3); // for displaying on LCD, in BGR565 format 
 
    bool btn_pressed = 0, classified = 0; 
    image_buffer_t src_image; 
    memset(&src_image, 0, sizeof(image_buffer_t)); 
    src_image.width = MODEL_WIDTH; 
    src_image.height = MODEL_HEIGHT; 
    src_image.format = IMAGE_FORMAT_RGB888; 
    src_image.virt_addr = (unsigned char *)rknn_app_ctx.input_mems[0]->virt_addr; 
    src_image.size = MODEL_WIDTH * MODEL_HEIGHT * 3; 
 
    cv::Mat model_input(MODEL_HEIGHT, MODEL_WIDTH, CV_8UC3, rknn_app_ctx.input_mems[0]->virt_addr); 
 
    signal(SIGINT, handle_sigint); 
    while (!stop_flag) 
    { 
        uint8_t btn_infer = DEV_Digital_Read(BTN_A); 
 
        if (btn_infer) 
        { 
            btn_pressed = !btn_pressed; 
            classified = 0; 
            printf("BTN_A pressed, btn_pressed=%d\n", btn_pressed); 
            DEV_Delay_ms(200); // debounce delay 
        } 
 
        if (!btn_pressed) 
        { 
            cap >> img_capture; 
            if (img_capture.empty()) 
            { 
                printf("Empty frame\n"); 
                continue; 
            }
            cv::cvtColor(img_capture, img_display, cv::COLOR_BGR2BGR565); 
            Paint_DrawImage((unsigned char *)img_display.data, 0, 0, DISP_WIDTH, DISP_HEIGHT); 
            LCD_Display(BlackImage); 
        } 
        else 
        { 
            if (!classified) 
            { 
                cv::resize(img_capture, model_input, model_input.size(), 0, 0, cv::INTER_LINEAR);
                cv::cvtColor(model_input, model_input, cv::COLOR_BGR2RGB); 
 
                int topk = 2; 
                mobilenet_result result[topk]; 
                ret = inference_mobilenet_model(&rknn_app_ctx, &src_image, result, topk); 
 
                if (ret != 0) 
                { 
                    printf("init_mobilenet_model fail! ret=%d\n", ret); 
                    goto out; 
                } 
 
                char text_buffer[100]; 
                printf("Top %d results:\n", topk); 

                sprintf(text_buffer, "Hasil: %s", lines[result[0].cls]); 
                cv::putText( 
                    img_capture, text_buffer, 
                    cv::Point(4, 24), 
                    cv::FONT_HERSHEY_SIMPLEX, 
                    0.6, cv::Scalar(0, 255, 0), 1);
                
                sprintf(text_buffer, "Detail"); 
                cv::putText( 
                    img_capture, text_buffer, 
                    cv::Point(4, 48), 
                    cv::FONT_HERSHEY_SIMPLEX, 
                    0.5, cv::Scalar(0, 0, 255), 1); 
 
                for (int i = 0; i < topk; i++) 
                { 
                    printf("[%d] score=%.6f class=%s\n", result[i].cls, result[i].score, lines[result[i].cls]); 
                    sprintf(text_buffer, "%s: %.2f", lines[result[i].cls], result[i].score); 
                    cv::putText( 
                        img_capture, text_buffer, 
                        cv::Point(4, 48 + (i + 1) * 20), 
                        cv::FONT_HERSHEY_SIMPLEX, 
                        0.4, cv::Scalar(0, 0, 255), 1); 
                } 
 
                cv::cvtColor(img_capture, img_display, cv::COLOR_BGR2BGR565); 
                Paint_DrawImage((unsigned char *)img_display.data, 0, 0, DISP_WIDTH, DISP_HEIGHT); 
                LCD_Display(BlackImage); 
                classified = 1; 
            } 
        } 
    } 
 
out: 
    cap.release(); 
    DEV_SPIExit(); 
    LCD_BL_0; 
    release_mobilenet_model(&rknn_app_ctx); 
    free_lines(lines, line_count); 
 
    return 0; 
}
