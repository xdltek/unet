/**
 * @file main.cpp
 * @brief NGS UNet/CNN pipeline entry point. See ngs_unet/README.md for the full workflow.
 */
#include "unet.h"

#include "argparse/argparse.hpp"
#include "logger.h"
#include "utils.hpp"

#include <opencv2/opencv.hpp>

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace {

// Default assets are bundled inside this demo so it can run without reading the Python NGS folder.
const char* DEFAULT_UNET_MODEL_PATH = "models/unet_cluster.onnx";
const char* DEFAULT_CNN_MODEL_PATH = "models/base_cnn.onnx";
const char* DEFAULT_IMAGE_DIR = "sequencing_pipeline";
const char* DEFAULT_OUTPUT_DIR = "final_demo_result";

// NGS demo defaults: process 100 sequencing cycles and keep small DNA clusters.
const int DEFAULT_START_CYCLE = 0;
const int DEFAULT_CYCLE_COUNT = 100;
const float DEFAULT_THRESHOLD = 0.5F;
const int DEFAULT_MIN_AREA = 3;

// Four fluorescence channels are loaded in the same order expected by the trained models.
const std::vector<std::string> CHANNEL_SUFFIXES = {"chA", "chC", "chG", "chT"};
// CNN output order matches train_cnn.py: BASES = ["A", "C", "G", "T"].
const std::vector<std::string> BASE_LABELS = {"A", "C", "G", "T"};
// Overlay colors make base calls visible at a glance in the rendered cycle image.
const std::vector<cv::Scalar> BASE_COLORS = {
    cv::Scalar(0, 255, 0),     // A: green
    cv::Scalar(255, 255, 0),   // C: cyan
    cv::Scalar(0, 255, 255),   // G: yellow
    cv::Scalar(255, 0, 255),   // T: magenta
};

// Connected-component output used by the base-calling stage.
struct Cluster {
    int x;
    int y;
    int area;
};

// Final per-cluster call: component location plus the CNN base class and score.
struct BaseCall {
    Cluster cluster;
    int base_index;
    float score;
};

// Per-cycle model-only timing; excludes image load, thresholding, connected components, drawing, and file writes.
struct InferenceTiming {
    float cluster_ms;
    float cnn_ms;
    float total_ms;
};

/**
 * @brief Format an RPP tensor shape for logging.
 * @param dims RPP tensor dimensions returned by the model binding.
 * @return Shape string such as "[4, 128, 128]".
 */
std::string dims_to_string(const infer1::Dims& dims)
{
    std::ostringstream oss;
    oss << "[";
    for (int i = 0; i < dims.nbDims; ++i) {
        if (i > 0) {
            oss << ", ";
        }
        oss << dims.d[i];
    }
    oss << "]";
    return oss.str();
}

/**
 * @brief Convert a cycle index to the three-digit filename token used by the dataset.
 * @param cycle Numeric sequencing cycle index.
 * @return Zero-padded cycle id, for example "000".
 */
std::string format_cycle(int cycle)
{
    std::ostringstream oss;
    oss << std::setw(3) << std::setfill('0') << cycle;
    return oss.str();
}

/**
 * @brief Resolve a user path from the current build directory or nearby source directories.
 * @param requested_path User-provided or default path to an existing file or directory.
 * @return First existing candidate path, or the expanded path when no candidate exists.
 */
std::filesystem::path resolve_existing_path(const std::string& requested_path)
{
    if (requested_path.empty()) {
        return {};
    }

    std::filesystem::path path(expand_user_path(requested_path));
    if (std::filesystem::exists(path)) {
        return path;
    }
    if (path.is_absolute()) {
        return path;
    }

    // Demo runs usually start from ngs_unet/build, so try cwd and parent source paths.
    const auto current = std::filesystem::current_path();
    const std::vector<std::filesystem::path> candidates = {
        current / path,
        current.parent_path() / path,
        current.parent_path().parent_path() / path,
    };

    for (const auto& candidate : candidates) {
        if (std::filesystem::exists(candidate)) {
            return candidate;
        }
    }

    return path;
}

/**
 * @brief Load one sequencing cycle as four normalized channels and one NCHW tensor.
 * @param cycle Sequencing cycle index to load.
 * @param image_dir Directory containing img_XXX_chA/chC/chG/chT.png files.
 * @param width Model input width in pixels.
 * @param height Model input height in pixels.
 * @param channels Output normalized OpenCV channel images in A/C/G/T channel order.
 * @param nchw_tensor Output float tensor laid out as [4, height, width].
 * @return True when at least one channel image exists for the cycle.
 */
bool load_4_channels(int cycle,
                     const std::filesystem::path& image_dir,
                     int width,
                     int height,
                     std::vector<cv::Mat>& channels,
                     std::vector<float>& nchw_tensor)
{
    channels.clear();
    nchw_tensor.assign(CHANNEL_SUFFIXES.size() * static_cast<size_t>(height) * static_cast<size_t>(width), 0.0F);

    bool any_channel_loaded = false;
    const std::string cycle_id = format_cycle(cycle);

    for (size_t c = 0; c < CHANNEL_SUFFIXES.size(); ++c) {
        // Build the channel filename used by the generated sequencing dataset.
        const auto image_path = image_dir / ("img_" + cycle_id + "_" + CHANNEL_SUFFIXES[c] + ".png");
        cv::Mat gray = cv::imread(image_path.string(), cv::IMREAD_GRAYSCALE);

        // Missing channel files become zeros, matching the Python demo fallback behavior.
        if (gray.empty()) {
            gray = cv::Mat::zeros(height, width, CV_8UC1);
        } else {
            any_channel_loaded = true;
            cv::resize(gray, gray, cv::Size(width, height));
        }

        cv::Mat float_channel;
        gray.convertTo(float_channel, CV_32FC1, 1.0 / 255.0);
        if (!float_channel.isContinuous()) {
            // Keep the backing data contiguous before copying it into the RPP input tensor.
            float_channel = float_channel.clone();
        }

        // Pack the model input as NCHW planes: A plane, C plane, G plane, T plane.
        const size_t plane_size = static_cast<size_t>(height) * static_cast<size_t>(width);
        std::copy(float_channel.ptr<float>(),
                  float_channel.ptr<float>() + plane_size,
                  nchw_tensor.begin() + static_cast<std::ptrdiff_t>(c * plane_size));
        channels.push_back(float_channel);
    }

    return any_channel_loaded;
}

/**
 * @brief Build a grayscale background image by averaging the four fluorescence channels.
 * @param channels Normalized A/C/G/T channel images.
 * @return 8-bit grayscale image used as the overlay background.
 */
cv::Mat average_channel_image(const std::vector<cv::Mat>& channels)
{
    // Average normalized channels so weak signals from every base remain visible.
    cv::Mat mean = cv::Mat::zeros(channels[0].size(), CV_32FC1);
    for (const auto& channel : channels) {
        mean += channel;
    }
    mean /= static_cast<float>(channels.size());

    cv::Mat gray;
    mean.convertTo(gray, CV_8UC1, 255.0);
    return gray;
}

/**
 * @brief Convert the UNet probability plane into a binary cluster mask.
 * @param output_data Flattened UNet output from RPP inference.
 * @param output_width UNet output width in pixels.
 * @param output_height UNet output height in pixels.
 * @param threshold Probability threshold used to mark cluster pixels.
 * @return 8-bit mask with 1 for detected cluster pixels and 0 for background.
 */
cv::Mat threshold_unet_output(const std::vector<float>& output_data,
                              int output_width,
                              int output_height,
                              float threshold)
{
    const size_t plane_size = static_cast<size_t>(output_width) * static_cast<size_t>(output_height);
    if (output_data.size() < plane_size) {
        return {};
    }

    // Threshold the first output plane into the binary mask used by connected components.
    cv::Mat mask(output_height, output_width, CV_8UC1);
    for (int y = 0; y < output_height; ++y) {
        auto* row = mask.ptr<unsigned char>(y);
        const size_t row_offset = static_cast<size_t>(y) * static_cast<size_t>(output_width);
        for (int x = 0; x < output_width; ++x) {
            row[x] = output_data[row_offset + static_cast<size_t>(x)] > threshold ? 1U : 0U;
        }
    }

    return mask;
}

/**
 * @brief Find DNA cluster centers from the thresholded UNet mask.
 * @param mask Binary UNet mask with non-zero pixels marking candidate clusters.
 * @param min_area Minimum connected-component area to keep.
 * @return Cluster centers and areas in pixel coordinates.
 */
std::vector<Cluster> get_cluster_centers(const cv::Mat& mask, int min_area)
{
    std::vector<Cluster> clusters;
    if (mask.empty()) {
        return clusters;
    }

    cv::Mat labels;
    cv::Mat stats;
    cv::Mat centroids;
    // OpenCV connected components converts the segmentation mask into cluster candidates.
    const int num_labels = cv::connectedComponentsWithStats(mask, labels, stats, centroids, 4);

    // Label 0 is background; each remaining label is a candidate DNA cluster.
    for (int i = 1; i < num_labels; ++i) {
        const int area = stats.at<int>(i, cv::CC_STAT_AREA);
        if (area < min_area) {
            continue;
        }
        const int cx = static_cast<int>(centroids.at<double>(i, 0));
        const int cy = static_cast<int>(centroids.at<double>(i, 1));
        clusters.push_back({cx, cy, area});
    }

    return clusters;
}

/**
 * @brief Extract a four-channel patch around one cluster and pack it for CNN inference.
 * @param channels Normalized A/C/G/T channel images.
 * @param center_x Cluster center x coordinate in pixels.
 * @param center_y Cluster center y coordinate in pixels.
 * @param patch_width CNN input patch width in pixels.
 * @param patch_height CNN input patch height in pixels.
 * @param nchw_tensor Output float tensor laid out as [4, patch_height, patch_width].
 * @return True when the requested patch is fully inside the image.
 */
bool build_patch_tensor(const std::vector<cv::Mat>& channels,
                        int center_x,
                        int center_y,
                        int patch_width,
                        int patch_height,
                        std::vector<float>& nchw_tensor)
{
    if (channels.size() != CHANNEL_SUFFIXES.size() || patch_width <= 0 || patch_height <= 0) {
        return false;
    }

    const int image_width = channels[0].cols;
    const int image_height = channels[0].rows;
    // Match the Python CNN demo: crop a 24x24 window centered on the cluster when possible.
    const int x1 = std::max(0, center_x - patch_width / 2);
    const int y1 = std::max(0, center_y - patch_height / 2);
    const int x2 = x1 + patch_width;
    const int y2 = y1 + patch_height;
    if (x2 > image_width || y2 > image_height) {
        return false;
    }

    const size_t plane_size = static_cast<size_t>(patch_width) * static_cast<size_t>(patch_height);
    nchw_tensor.assign(channels.size() * plane_size, 0.0F);
    const cv::Rect roi(x1, y1, patch_width, patch_height);

    // Copy each channel patch into its own NCHW plane for the CNN model.
    for (size_t c = 0; c < channels.size(); ++c) {
        const cv::Mat patch = channels[c](roi);
        for (int y = 0; y < patch_height; ++y) {
            const float* row = patch.ptr<float>(y);
            const size_t dst_offset = c * plane_size + static_cast<size_t>(y) * static_cast<size_t>(patch_width);
            std::copy(row,
                      row + patch_width,
                      nchw_tensor.begin() + static_cast<std::ptrdiff_t>(dst_offset));
        }
    }

    return true;
}

/**
 * @brief Run the CNN base caller for a single cluster.
 * @param cluster Cluster center selected from the UNet mask.
 * @param channels Normalized A/C/G/T cycle images.
 * @param cnn RPP-backed CNN model wrapper.
 * @param score Output best class score from the CNN logits.
 * @param inference_ms Output CNN model inference time for this cluster patch.
 * @return Base index in A/C/G/T order, or -1 when the cluster cannot be called.
 */
int predict_base(const Cluster& cluster,
                 const std::vector<cv::Mat>& channels,
                 Unet& cnn,
                 float& score,
                 float& inference_ms)
{
    inference_ms = 0.0F;

    std::vector<float> patch_tensor;
    // Crop and pack the local cluster patch before handing it to the CNN.
    if (!build_patch_tensor(channels,
                            cluster.x,
                            cluster.y,
                            cnn.getInputWidth(),
                            cnn.getInputHeight(),
                            patch_tensor)) {
        return -1;
    }

    std::vector<float> output_data;
    float average_ms = 0.0F;
    // RPP CNN inference returns four logits in A/C/G/T order.
    if (!cnn.infer(patch_tensor, 1, output_data, average_ms)) {
        return -1;
    }
    inference_ms = average_ms;
    if (output_data.size() < BASE_LABELS.size()) {
        return -1;
    }

    int best_index = -1;
    score = -std::numeric_limits<float>::infinity();
    // Argmax selects the most likely DNA base for this cluster.
    for (size_t i = 0; i < BASE_LABELS.size(); ++i) {
        if (output_data[i] > score) {
            score = output_data[i];
            best_index = static_cast<int>(i);
        }
    }

    return best_index;
}

/**
 * @brief Run CNN base calling for every UNet cluster that has a valid patch.
 * @param clusters DNA cluster centers from the UNet mask.
 * @param channels Normalized A/C/G/T cycle images.
 * @param cnn RPP-backed CNN model wrapper.
 * @param cnn_inference_ms Output sum of CNN model inference time across all valid cluster patches.
 * @return Base calls for clusters that were successfully classified.
 */
std::vector<BaseCall> call_cluster_bases(const std::vector<Cluster>& clusters,
                                         const std::vector<cv::Mat>& channels,
                                         Unet& cnn,
                                         float& cnn_inference_ms)
{
    std::vector<BaseCall> calls;
    calls.reserve(clusters.size());
    cnn_inference_ms = 0.0F;

    // Each cluster is classified independently using the same CNN engine.
    for (const auto& cluster : clusters) {
        float score = 0.0F;
        float patch_inference_ms = 0.0F;
        const int base_index = predict_base(cluster, channels, cnn, score, patch_inference_ms);
        if (base_index < 0) {
            continue;
        }
        cnn_inference_ms += patch_inference_ms;
        calls.push_back({cluster, base_index, score});
    }

    return calls;
}

/**
 * @brief Build per-cycle model-only timing from the UNet and CNN inference measurements.
 * @param cluster_ms UNet cluster model inference time in milliseconds.
 * @param cnn_ms Sum of CNN base-calling model inference times in milliseconds.
 * @return Cluster, CNN, and combined inference times.
 */
InferenceTiming make_inference_timing(float cluster_ms, float cnn_ms)
{
    return {cluster_ms, cnn_ms, cluster_ms + cnn_ms};
}

/**
 * @brief Convert a CNN class index to a DNA base label.
 * @param base_index CNN output class index.
 * @return "A", "C", "G", "T", or "N" for an invalid index.
 */
std::string base_label(int base_index)
{
    if (base_index >= 0 && base_index < static_cast<int>(BASE_LABELS.size())) {
        return BASE_LABELS[static_cast<size_t>(base_index)];
    }
    return "N";
}

/**
 * @brief Concatenate per-cluster base labels into the per-cycle sequence string.
 * @param calls Base calls generated for one sequencing cycle.
 * @return Sequence string in cluster iteration order.
 */
std::string called_sequence(const std::vector<BaseCall>& calls)
{
    std::string sequence;
    sequence.reserve(calls.size());
    // Preserve connected-component order so text output matches the overlay call order.
    for (const auto& call : calls) {
        sequence += base_label(call.base_index);
    }
    return sequence;
}

/**
 * @brief Save the binary mask and an overlay that colors A/C/G/T calls differently.
 * @param cycle Sequencing cycle index used in output filenames.
 * @param output_dir Directory for generated PNG outputs.
 * @param channels Normalized A/C/G/T cycle images.
 * @param mask Binary UNet mask.
 * @param calls Base calls to render on the overlay.
 * @return True when both PNG files are written successfully.
 */
bool save_inference_images(int cycle,
                           const std::filesystem::path& output_dir,
                           const std::vector<cv::Mat>& channels,
                           const cv::Mat& mask,
                           const std::vector<BaseCall>& calls)
{
    // Ensure the result directory exists before writing per-cycle artifacts.
    std::filesystem::create_directories(output_dir);

    cv::Mat display_mask = mask;
    if (display_mask.size() != channels[0].size()) {
        // Keep the mask aligned with the original display size if model output differs.
        cv::resize(display_mask, display_mask, channels[0].size(), 0.0, 0.0, cv::INTER_NEAREST);
    }

    // Build the visual background and red segmentation overlay.
    cv::Mat gray = average_channel_image(channels);
    cv::Mat base_img;
    cv::cvtColor(gray, base_img, cv::COLOR_GRAY2BGR);

    cv::Mat red_mask = cv::Mat::zeros(base_img.size(), base_img.type());
    red_mask.setTo(cv::Scalar(0, 0, 255), display_mask > 0);

    cv::Mat overlay;
    cv::addWeighted(base_img, 0.7, red_mask, 0.3, 0.0, overlay);

    // Draw each called base with a stable base-specific color and text label.
    for (const auto& call : calls) {
        const cv::Scalar color = BASE_COLORS[static_cast<size_t>(call.base_index) % BASE_COLORS.size()];
        const cv::Point center(call.cluster.x, call.cluster.y);
        const std::string label = base_label(call.base_index);
        cv::circle(overlay, center, 4, color, -1);
        cv::putText(overlay,
                    label,
                    cv::Point(call.cluster.x + 5, call.cluster.y - 5),
                    cv::FONT_HERSHEY_SIMPLEX,
                    0.38,
                    cv::Scalar(0, 0, 0),
                    2,
                    cv::LINE_AA);
        cv::putText(overlay,
                    label,
                    cv::Point(call.cluster.x + 5, call.cluster.y - 5),
                    cv::FONT_HERSHEY_SIMPLEX,
                    0.38,
                    color,
                    1,
                    cv::LINE_AA);
    }

    cv::Mat mask_u8;
    display_mask.convertTo(mask_u8, CV_8UC1, 255.0);

    // Keep output filenames compatible with the Python demo naming style.
    const std::string cycle_id = format_cycle(cycle);
    const auto mask_path = output_dir / ("cycle_" + cycle_id + "_mask.png");
    const auto overlay_path = output_dir / ("cycle_" + cycle_id + "_overlay.png");

    return cv::imwrite(mask_path.string(), mask_u8) && cv::imwrite(overlay_path.string(), overlay);
}

/**
 * @brief Convert an output directory argument to an absolute path.
 * @param requested_path User-provided or default output directory path.
 * @return Absolute output directory path.
 */
std::filesystem::path resolve_output_path(const std::string& requested_path)
{
    std::filesystem::path path(expand_user_path(requested_path));
    if (path.is_absolute()) {
        return path;
    }
    return std::filesystem::current_path() / path;
}

} // namespace

/**
 * @brief Parse CLI options and run the full NGS UNet segmentation plus CNN base-calling workflow.
 * @param argc Command-line argument count.
 * @param argv Command-line argument vector.
 * @return EXIT_SUCCESS when at least one cycle is processed successfully.
 */
int main(int argc, char** argv)
{
    // CLI defaults point to assets copied into the ngs_unet demo folder.
    std::string unet_model_path_arg = DEFAULT_UNET_MODEL_PATH;
    std::string cnn_model_path_arg = DEFAULT_CNN_MODEL_PATH;
    std::string image_dir_arg = DEFAULT_IMAGE_DIR;
    std::string output_dir_arg = DEFAULT_OUTPUT_DIR;
    int start_cycle = DEFAULT_START_CYCLE;
    int cycle_count = DEFAULT_CYCLE_COUNT;
    int inference_count = 1;
    int min_area = DEFAULT_MIN_AREA;
    float threshold = DEFAULT_THRESHOLD;
    bool verbose = false;

    // argparse collects model paths, dataset path, cycle range, and RPP logging controls.
    argparse::ArgumentParser program("ngs_unet demo", "0.1", argparse::default_arguments::help);
    program.add_argument("-o", "--onnx")
        .default_value(unet_model_path_arg)
        .store_into(unet_model_path_arg)
        .help("path to the UNet ONNX model file.");
    program.add_argument("--cnn")
        .default_value(cnn_model_path_arg)
        .store_into(cnn_model_path_arg)
        .help("path to the CNN base-calling ONNX model file.");
    program.add_argument("-d", "--image-dir")
        .default_value(image_dir_arg)
        .store_into(image_dir_arg)
        .help("directory containing img_XXX_chA/chC/chG/chT.png files.");
    program.add_argument("--output")
        .default_value(output_dir_arg)
        .store_into(output_dir_arg)
        .help("directory for generated mask and overlay images.");
    program.add_argument("--start")
        .default_value(start_cycle)
        .store_into(start_cycle)
        .help("first cycle index to process.");
    program.add_argument("--cycles")
        .default_value(cycle_count)
        .store_into(cycle_count)
        .help("number of cycles to process.");
    program.add_argument("--threshold")
        .default_value(threshold)
        .store_into(threshold)
        .help("UNet probability threshold for binary mask generation.");
    program.add_argument("--min-area")
        .default_value(min_area)
        .store_into(min_area)
        .help("minimum connected-component area kept as a DNA cluster.");
    program.add_argument("--loop")
        .default_value(inference_count)
        .store_into(inference_count)
        .help("timed inference loop count per cycle.");
    program.add_argument("-v", "--verbose")
        .default_value(false)
        .implicit_value(true)
        .store_into(verbose)
        .help("show verbose RPP log.");

    // Normalize short options using the helper shared with the C++ demo family.
    auto preprocessed_arguments = preprocess_args(argc, argv);
    std::vector<const char*> fixed_arguments;
    to_char_argument_vector(preprocessed_arguments, argv, fixed_arguments);
    try {
        program.parse_args(static_cast<int>(fixed_arguments.size()), fixed_arguments.data());
    } catch (const std::exception& err) {
        std::cerr << err.what() << std::endl;
        std::cerr << program << std::endl;
        return EXIT_FAILURE;
    }

    sample::gLogger.setReportableSeverity(
        verbose ? infer1::ILogger::Severity::kVERBOSE : infer1::ILogger::Severity::kERROR);

    // Resolve default relative paths from the build directory back to the demo source tree.
    const auto unet_model_path = resolve_existing_path(unet_model_path_arg);
    const auto cnn_model_path = resolve_existing_path(cnn_model_path_arg);
    const auto image_dir = resolve_existing_path(image_dir_arg);
    const auto output_dir = resolve_output_path(output_dir_arg);

    // Validate all input assets before building RPP engines.
    if (!std::filesystem::exists(unet_model_path)) {
        std::cerr << "Cannot find UNet ONNX model file: " << unet_model_path << std::endl;
        return EXIT_FAILURE;
    }
    if (!std::filesystem::exists(cnn_model_path)) {
        std::cerr << "Cannot find CNN ONNX model file: " << cnn_model_path << std::endl;
        return EXIT_FAILURE;
    }
    if (!std::filesystem::exists(image_dir) || !std::filesystem::is_directory(image_dir)) {
        std::cerr << "Cannot find image directory: " << image_dir << std::endl;
        return EXIT_FAILURE;
    }
    if (cycle_count < 1) {
        std::cerr << "--cycles must be at least 1." << std::endl;
        return EXIT_FAILURE;
    }

    sample::user_visible_stream_log("UNet model path: ", unet_model_path.string());
    sample::user_visible_stream_log("CNN model path: ", cnn_model_path.string());
    sample::user_visible_stream_log("Image directory: ", image_dir.string());
    sample::user_visible_stream_log("Output directory: ", output_dir.string());

    // Build RPP engines once, then reuse them across all sequencing cycles.
    Unet unet(unet_model_path.string());
    if (!unet.init_engine()) {
        return EXIT_FAILURE;
    }
    Unet cnn(cnn_model_path.string());
    if (!cnn.init_engine()) {
        return EXIT_FAILURE;
    }

    // Guard model compatibility before the cycle loop starts.
    if (unet.getInputChannels() != static_cast<int>(CHANNEL_SUFFIXES.size())) {
        std::cerr << "The NGS UNet demo expects 4 input channels, but the model input is "
                  << unet.getInputChannels() << " channels." << std::endl;
        return EXIT_FAILURE;
    }
    if (cnn.getInputChannels() != static_cast<int>(CHANNEL_SUFFIXES.size())) {
        std::cerr << "The NGS CNN demo expects 4 input channels, but the model input is "
                  << cnn.getInputChannels() << " channels." << std::endl;
        return EXIT_FAILURE;
    }
    if (cnn.getOutputSize() < BASE_LABELS.size()) {
        std::cerr << "The NGS CNN output must contain at least 4 base logits." << std::endl;
        return EXIT_FAILURE;
    }

    sample::user_visible_stream_log("UNet input dims: ", dims_to_string(unet.getInputDimensions()));
    sample::user_visible_stream_log("UNet output dims: ", dims_to_string(unet.getOutputDimensions()));
    sample::user_visible_stream_log("CNN input dims: ", dims_to_string(cnn.getInputDimensions()));
    sample::user_visible_stream_log("CNN output dims: ", dims_to_string(cnn.getOutputDimensions()));

    // Open text outputs that summarize cluster coordinates and final base-call strings.
    std::filesystem::create_directories(output_dir);
    std::ofstream clusters_file(output_dir / "clusters_result.txt");
    if (!clusters_file.is_open()) {
        std::cerr << "Failed to open clusters_result.txt in output directory." << std::endl;
        return EXIT_FAILURE;
    }
    std::ofstream basecall_file(output_dir / "basecall_result.txt");
    if (!basecall_file.is_open()) {
        std::cerr << "Failed to open basecall_result.txt in output directory." << std::endl;
        return EXIT_FAILURE;
    }
    std::ofstream performance_file(output_dir / "performance_result.txt");
    if (!performance_file.is_open()) {
        std::cerr << "Failed to open performance_result.txt in output directory." << std::endl;
        return EXIT_FAILURE;
    }

    int processed = 0;
    // Process each requested cycle through channel loading, UNet segmentation, CNN base calling, and export.
    for (int cycle = start_cycle; cycle < start_cycle + cycle_count; ++cycle) {
        std::vector<cv::Mat> channels;
        std::vector<float> input_tensor;
        // Load and pack the four fluorescence channels for the UNet input.
        const bool loaded = load_4_channels(cycle,
                                            image_dir,
                                            unet.getInputWidth(),
                                            unet.getInputHeight(),
                                            channels,
                                            input_tensor);
        if (!loaded) {
            std::cerr << "No channel images found for cycle " << format_cycle(cycle) << "; stopping." << std::endl;
            break;
        }

        std::vector<float> output_data;
        float cluster_inference_ms = 0.0F;
        // RPP UNet inference produces the cluster probability mask for this cycle.
        if (!unet.infer(input_tensor, inference_count, output_data, cluster_inference_ms)) {
            return EXIT_FAILURE;
        }

        // Threshold UNet output and convert the mask into cluster centers.
        cv::Mat mask = threshold_unet_output(output_data, unet.getOutputWidth(), unet.getOutputHeight(), threshold);
        if (mask.empty()) {
            std::cerr << "Failed to build mask for cycle " << format_cycle(cycle) << "." << std::endl;
            return EXIT_FAILURE;
        }

        auto clusters = get_cluster_centers(mask, min_area);
        float cnn_inference_ms = 0.0F;
        auto calls = call_cluster_bases(clusters, channels, cnn, cnn_inference_ms);
        const std::string sequence = called_sequence(calls);
        const InferenceTiming timing = make_inference_timing(cluster_inference_ms, cnn_inference_ms);

        // Write visual artifacts: binary mask plus colored A/C/G/T overlay.
        if (!save_inference_images(cycle, output_dir, channels, mask, calls)) {
            std::cerr << "Failed to save output images for cycle " << format_cycle(cycle) << "." << std::endl;
            return EXIT_FAILURE;
        }

        // Record coordinates, called bases, and CNN scores for downstream inspection.
        clusters_file << "Cycle " << format_cycle(cycle)
                      << " | clusters=" << clusters.size()
                      << " | calls=" << calls.size()
                      << " | sequence=" << (sequence.empty() ? "none" : sequence)
                      << " | centers=";
        for (size_t i = 0; i < calls.size(); ++i) {
            if (i > 0) {
                clusters_file << ";";
            }
            clusters_file << "(" << calls[i].cluster.x
                          << "," << calls[i].cluster.y
                          << "," << base_label(calls[i].base_index)
                          << "," << std::fixed << std::setprecision(3) << calls[i].score
                          << ")";
        }
        clusters_file << "\n";

        basecall_file << "Cycle " << format_cycle(cycle)
                      << " | " << (sequence.empty() ? "none" : sequence) << "\n";

        // Record only model inference timings: cluster model, CNN model, and their sum.
        performance_file << "Cycle " << format_cycle(cycle)
                         << " | cluster_inference_ms=" << std::fixed << std::setprecision(3) << timing.cluster_ms
                         << " | cnn_inference_ms=" << std::fixed << std::setprecision(3) << timing.cnn_ms
                         << " | total_inference_ms=" << std::fixed << std::setprecision(3) << timing.total_ms
                         << "\n";

        // Print only model inference timings for command-line performance checks.
        std::cout << "Cycle " << format_cycle(cycle)
                  << " | cluster_inference_ms=" << std::fixed << std::setprecision(3) << timing.cluster_ms
                  << " | cnn_inference_ms=" << std::fixed << std::setprecision(3) << timing.cnn_ms
                  << " | total_inference_ms=" << std::fixed << std::setprecision(3) << timing.total_ms
                  << std::endl;
        ++processed;
    }

    std::cout << "NGS UNet inference complete. Processed " << processed << " cycle(s)." << std::endl;
    std::cout << "Results saved to: " << output_dir << std::endl;

    return processed > 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
