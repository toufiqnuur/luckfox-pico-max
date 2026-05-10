#include <dirent.h>
#include <vector>
#include <signal.h>
#include <sys/stat.h>

#include "retinaface.h"
#include "common.h"
#include "LCD_Driver.h"
#include "GUI_Paint.h"

extern UWORD *BlackImage;

#define BTN_A (59) 
#define BTN_B (58) 

volatile sig_atomic_t stop_flag = 0;
void handle_sigint(int sig) { stop_flag = 1; }

// ─────────────────────────────────────────────
// App mode
// ─────────────────────────────────────────────
typedef enum {
    MODE_NORMAL = 0,   // Retinaface + Facenet (recognition)
    MODE_REGISTER,     // Retinaface only, waiting for BTN_B
    MODE_CONFIRM,      // Waiting for BTN_A to confirm reload
} AppMode;

// ─────────────────────────────────────────────
// Helpers
// ─────────────────────────────────────────────
std::vector<std::vector<float>> reference_embeddings;
std::vector<std::string>        reference_names;

void load_reference_faces(const char *folder_path,
                          std::vector<std::vector<float>> &embeddings,
                          std::vector<std::string>        &names,
                          rknn_app_context_t              &facenet_ctx,
                          cv::Mat                         &facenet_input);

/**
 * Scan the reference folder and return the next available person-N index.
 * e.g. if person-1.jpg and person-2.jpg exist, returns 3.
 */
int get_next_person_index(const char *folder_path)
{
    int max_index = 0;
    DIR *dir = opendir(folder_path);
    if (!dir) return 1;

    struct dirent *ent;
    while ((ent = readdir(dir)) != NULL)
    {
        int idx = 0;
        if (sscanf(ent->d_name, "person-%d.jpg", &idx) == 1)
        {
            if (idx > max_index) max_index = idx;
        }
    }
    closedir(dir);
    return max_index + 1;
}

/**
 * Among all detected faces, return the index of the one with the
 * largest bounding-box area (closest to the camera).
 * Returns -1 if od_results.count == 0.
 */
int get_largest_face_index(const object_detect_result_list *od_results)
{
    int   best_idx  = -1;
    int   best_area = 0;

    for (int i = 0; i < od_results->count; i++)
    {
        const object_detect_result *r = &od_results->results[i];
        int w    = r->box.right  - r->box.left;
        int h    = r->box.bottom - r->box.top;
        int area = w * h;
        if (area > best_area)
        {
            best_area = area;
            best_idx  = i;
        }
    }
    return best_idx;
}

/**
 * Simple debounce: returns true only on the rising edge (release) of a button.
 * Call this every loop iteration with the raw GPIO reading.
 */
static inline bool button_rising_edge(uint8_t current, uint8_t *prev)
{
    bool edge = (*prev == 0) && (current != 0);
    *prev = current;
    return edge;
}

// ─────────────────────────────────────────────
// main
// ─────────────────────────────────────────────
int main(int argc, char **argv)
{
    if (argc != 4)
    {
        printf("Usage: %s <retinaface_model> <facenet_model> <reference_folder>\n", argv[0]);
        return -1;
    }

    const char *model_path      = argv[1];
    const char *model_path2     = argv[2];
    const char *reference_folder = argv[3];

    // Model dimensions
    int retina_width   = 640;
    int retina_height  = 640;
    int facenet_width  = 160;
    int facenet_height = 160;

    // Display dimensions
    int disp_width  = 320;
    int disp_height = 240;

    int ret;
    rknn_app_context_t app_retinaface_ctx;
    rknn_app_context_t app_facenet_ctx;
    object_detect_result_list od_results;

    memset(&app_retinaface_ctx, 0, sizeof(rknn_app_context_t));
    memset(&app_facenet_ctx,    0, sizeof(rknn_app_context_t));

    // ── LCD init ──────────────────────────────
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

    // ── GPIO buttons ─────────────────────────
    DEV_GPIO_Mode(BTN_A, 0);
    DEV_GPIO_Mode(BTN_B, 0);

    uint8_t prev_btn_a = 0;
    uint8_t prev_btn_b = 0;

    // ── Model init ────────────────────────────
    printf("Initializing models...\n");
    init_retinaface_model(model_path, &app_retinaface_ctx);
    init_facenet_model(model_path2, &app_facenet_ctx);

    // ── Load reference faces ──────────────────
    printf("Loading reference faces...\n");
    cv::Mat facenet_input(facenet_height, facenet_width, CV_8UC3,
                          app_facenet_ctx.input_mems[0]->virt_addr);
    load_reference_faces(reference_folder,
                         reference_embeddings,
                         reference_names,
                         app_facenet_ctx,
                         facenet_input);

    uint8_t *facenet_output = (uint8_t *)(app_facenet_ctx.output_mems[0]->virt_addr);

    // Debug: dump reference embeddings
    printf("--- REFERENCE EMBEDDINGS (%zu faces) ---\n", reference_embeddings.size());
    for (size_t i = 0; i < reference_embeddings.size(); i++)
    {
        printf("  [%zu] %s: ", i, reference_names[i].c_str());
        for (int j = 0; j < 5; j++) printf("%.4f ", reference_embeddings[i][j]);
        printf("...\n");
    }
    printf("----------------------------------------\n");

    // ── OpenCV camera ─────────────────────────
    cv::VideoCapture cap;
    cv::Mat bgr(disp_height, disp_width, CV_8UC3);
    cv::Mat retina_input(retina_height, retina_width, CV_8UC3,
                         app_retinaface_ctx.input_mems[0]->virt_addr);

    cap.set(cv::CAP_PROP_FRAME_WIDTH,  disp_width);
    cap.set(cv::CAP_PROP_FRAME_HEIGHT, disp_height);
    cap.open(0);

    float *out_fp32 = (float *)malloc(sizeof(float) * 128);
    char   show_text[64];

    // ── App state ─────────────────────────────
    AppMode mode              = MODE_NORMAL;
    bool    captured_this_reg = false;  // did we capture in this registration session?

    signal(SIGINT, handle_sigint);

    // ═════════════════════════════════════════
    // Main loop
    // ═════════════════════════════════════════
    while (!stop_flag)
    {
        // ── Read buttons (debounced rising edge) ──
        uint8_t raw_a = DEV_Digital_Read(BTN_A);
        uint8_t raw_b = DEV_Digital_Read(BTN_B);
        bool pressed_a = button_rising_edge(raw_a, &prev_btn_a);
        bool pressed_b = button_rising_edge(raw_b, &prev_btn_b);

        // ── Button logic per mode ─────────────
        if (mode == MODE_NORMAL)
        {
            if (pressed_a)
            {
                printf("[BTN_A] Entering REGISTER MODE\n");
                mode              = MODE_REGISTER;
                captured_this_reg = false;
            }
        }
        else if (mode == MODE_REGISTER)
        {
            if (pressed_a)
            {
                // Cancel registration
                printf("[BTN_A] Registration cancelled, back to NORMAL\n");
                mode = MODE_NORMAL;
            }
            // BTN_B handled below after detection (needs od_results)
        }
        else if (mode == MODE_CONFIRM)
        {
            if (pressed_a)
            {
                // Reload embeddings and return to normal
                printf("[BTN_A] Reloading reference embeddings...\n");
                reference_embeddings.clear();
                reference_names.clear();
                load_reference_faces(reference_folder,
                                     reference_embeddings,
                                     reference_names,
                                     app_facenet_ctx,
                                     facenet_input);
                printf("Reloaded %zu faces.\n", reference_embeddings.size());
                mode = MODE_NORMAL;
            }
        }

        // ── Grab frame ───────────────────────
        cap >> bgr;
        if (bgr.empty()) continue;

        // ── Retinaface inference (always runs) ─
        cv::resize(bgr, retina_input, cv::Size(retina_width, retina_height),
                   0, 0, cv::INTER_LINEAR);
        ret = inference_retinaface_model(&app_retinaface_ctx, &od_results);
        if (ret != 0)
        {
            printf("inference_retinaface_model fail! ret=%d\n", ret);
            break;
        }

        // ── Draw bounding boxes + run Facenet (NORMAL only) ──
        for (int i = 0; i < od_results.count; i++)
        {
            object_detect_result *det = &od_results.results[i];

            // Map coordinates from retina space → display space
            mapCoordinates(bgr, retina_input, &det->box.left,  &det->box.top);
            mapCoordinates(bgr, retina_input, &det->box.right, &det->box.bottom);

            // Clamp to frame
            det->box.left   = std::max(0, det->box.left);
            det->box.top    = std::max(0, det->box.top);
            det->box.right  = std::min(bgr.cols - 1, det->box.right);
            det->box.bottom = std::min(bgr.rows - 1, det->box.bottom);

            cv::Scalar box_color = (mode == MODE_NORMAL)
                                 ? cv::Scalar(0, 255, 0)   // green  – recognition
                                 : cv::Scalar(0, 165, 255); // orange – register mode

            cv::rectangle(bgr,
                          cv::Point(det->box.left,  det->box.top),
                          cv::Point(det->box.right, det->box.bottom),
                          box_color, 1);

            if (mode == MODE_NORMAL)
            {
                // ── Facenet recognition ──────────────
                cv::Rect roi(det->box.left, det->box.top,
                             det->box.right  - det->box.left,
                             det->box.bottom - det->box.top);
                cv::Mat face_img = bgr(roi);
                letterbox(face_img, facenet_input);

                ret = rknn_run(app_facenet_ctx.rknn_ctx, nullptr);
                if (ret < 0) { printf("rknn_run fail! ret=%d\n", ret); break; }

                facenet_output = (uint8_t *)(app_facenet_ctx.output_mems[0]->virt_addr);
                output_normalization(&app_facenet_ctx, facenet_output, out_fp32);

                float best_score = 9999.0f;
                int   best_id    = -1;
                for (size_t r = 0; r < reference_embeddings.size(); r++)
                {
                    float d = get_duclidean_distance(reference_embeddings[r].data(), out_fp32);
                    if (d < best_score) { best_score = d; best_id = (int)r; }
                }

                if (best_id != -1 && best_score < 1.4f)
                    snprintf(show_text, sizeof(show_text), "%s=%.3f",
                             reference_names[best_id].c_str(), best_score);
                else
                    snprintf(show_text, sizeof(show_text), "Unknown=%.3f", best_score);

                cv::putText(bgr, show_text,
                            cv::Point(det->box.left, det->box.top - 8),
                            cv::FONT_HERSHEY_SIMPLEX, 0.5, box_color, 1);
            }
        } // end for each detection

        // ── REGISTER MODE: BTN_B capture ─────
        if (mode == MODE_REGISTER && pressed_b)
        {
            int largest = get_largest_face_index(&od_results);
            if (largest < 0)
            {
                printf("[BTN_B] No face detected, cannot capture.\n");
                // Show brief "No Face!" overlay
                cv::putText(bgr, "No Face Detected!",
                            cv::Point(10, disp_height / 2),
                            cv::FONT_HERSHEY_SIMPLEX, 0.6,
                            cv::Scalar(0, 0, 255), 2);
            }
            else
            {
                object_detect_result *det = &od_results.results[largest];

                // Build safe ROI (already clamped above)
                cv::Rect roi(det->box.left, det->box.top,
                             det->box.right  - det->box.left,
                             det->box.bottom - det->box.top);
                cv::Mat face_crop = bgr(roi).clone();

                // Determine filename
                int  next_idx = get_next_person_index(reference_folder);
                char save_path[512];
                snprintf(save_path, sizeof(save_path),
                         "%s/person-%d.jpg", reference_folder, next_idx);

                bool ok = cv::imwrite(save_path, face_crop);
                if (ok)
                {
                    printf("[BTN_B] Saved: %s\n", save_path);
                    captured_this_reg = true;
                    mode = MODE_CONFIRM;
                }
                else
                {
                    printf("[BTN_B] ERROR: could not write %s\n", save_path);
                }
            }
        }

        // ── Mode overlay text ─────────────────
        if (mode == MODE_REGISTER)
        {
            cv::putText(bgr, "REGISTER MODE",
                        cv::Point(4, 24),
                        cv::FONT_HERSHEY_SIMPLEX, 0.5,
                        cv::Scalar(0, 165, 255), 1);
            cv::putText(bgr, "B:Capture  A:Cancel",
                        cv::Point(4, 36),
                        cv::FONT_HERSHEY_SIMPLEX, 0.4,
                        cv::Scalar(0, 165, 255), 1);
        }
        else if (mode == MODE_CONFIRM)
        {
            cv::putText(bgr, "Saved! Press A",
                        cv::Point(4, 24),
                        cv::FONT_HERSHEY_SIMPLEX, 0.5,
                        cv::Scalar(255, 255, 0), 1);
            cv::putText(bgr, "to reload & confirm",
                        cv::Point(4, 36),
                        cv::FONT_HERSHEY_SIMPLEX, 0.4,
                        cv::Scalar(255, 255, 0), 1);
        }

        printf("[mode=%d] faces=%d\n", (int)mode, od_results.count);

        // ── LCD display ───────────────────────
        cv::cvtColor(bgr, bgr, cv::COLOR_BGR2BGR565);
        Paint_DrawImage((unsigned char *)bgr.data, 0, 0, disp_width, disp_height);
        LCD_Display(BlackImage);
    }

    // ── Cleanup ───────────────────────────────
    cap.release();
    DEV_SPIExit();
    LCD_BL_0;
    free(out_fp32);

    release_facenet_model(&app_facenet_ctx);
    release_retinaface_model(&app_retinaface_ctx);
    return 0;
}

// ─────────────────────────────────────────────
// load_reference_faces
// ─────────────────────────────────────────────
void load_reference_faces(const char                       *folder_path,
                          std::vector<std::vector<float>>  &embeddings,
                          std::vector<std::string>         &names,
                          rknn_app_context_t               &facenet_ctx,
                          cv::Mat                          &facenet_input)
{
    DIR           *dir;
    struct dirent *ent;

    if ((dir = opendir(folder_path)) == NULL)
    {
        printf("ERROR: cannot open folder %s\n", folder_path);
        return;
    }

    while ((ent = readdir(dir)) != NULL)
    {
        if (!strstr(ent->d_name, ".jpg") &&
            !strstr(ent->d_name, ".png") &&
            !strstr(ent->d_name, ".jpeg"))
            continue;

        std::string path = std::string(folder_path) + "/" + ent->d_name;
        printf("Loading: %s\n", path.c_str());

        cv::Mat img = cv::imread(path);
        if (img.empty())
        {
            printf("  WARNING: could not read %s, skipping.\n", path.c_str());
            continue;
        }

        letterbox(img, facenet_input);
        rknn_run(facenet_ctx.rknn_ctx, nullptr);

        uint8_t *output = (uint8_t *)(facenet_ctx.output_mems[0]->virt_addr);
        float    embedding[128];
        output_normalization(&facenet_ctx, output, embedding);

        embeddings.push_back(std::vector<float>(embedding, embedding + 128));

        // Strip extension for display name
        std::string filename = ent->d_name;
        size_t dot = filename.find_last_of(".");
        if (dot != std::string::npos) filename = filename.substr(0, dot);
        names.push_back(filename);

        printf("  Loaded: %s\n", ent->d_name);
    }
    closedir(dir);
}
