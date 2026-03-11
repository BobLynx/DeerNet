#include <image.hpp>

ImageFolderDataset::ImageFolderDataset(const std::string& root_dir) {
    std::map<std::string, int> class_to_idx;
    
    // Iterate through the directory to find class folders
    for (const auto& entry : fs::directory_iterator(root_dir)) {
        if (entry.is_directory()) {
            class_to_idx[entry.path().filename().string()] = num_classes++;
        }
    }

    // Map files to labels
    for (const auto& entry : fs::recursive_directory_iterator(root_dir)) {
        if (entry.is_regular_file()) {
            std::string ext = entry.path().extension().string();
            if (ext == ".jpg" || ext == ".JPEG" || ext == ".png") {
                std::string class_name = entry.path().parent_path().filename().string();
                file_paths.push_back(entry.path().string());
                labels.push_back(class_to_idx[class_name]);
            }
        }
    }
    std::cout << "Loaded " << file_paths.size() << " images from " << num_classes << " classes.\n";
}

// 2. get() Implementation
torch::data::Example<> ImageFolderDataset::get(size_t index) {
    // Read image
    cv::Mat img = cv::imread(file_paths[index], cv::IMREAD_COLOR);
    if (img.empty()) {
        throw std::runtime_error("Failed to load image: " + file_paths[index]);
    }

    // Resize to ImageNet standard (224x224)
    cv::resize(img, img, cv::Size(224, 224));
    cv::cvtColor(img, img, cv::COLOR_BGR2RGB);

    // Convert OpenCV Mat to LibTorch Tensor
    torch::Tensor tensor_img = torch::from_blob(img.data, {img.rows, img.cols, 3}, torch::kByte).clone();
    
    // HWC to CHW format: (224, 224, 3) -> (3, 224, 224)
    tensor_img = tensor_img.permute({2, 0, 1}).to(torch::kFloat32).div_(255.0);

    // Standard ImageNet Normalization
    tensor_img[0].sub_(0.485).div_(0.229);
    tensor_img[1].sub_(0.456).div_(0.224);
    tensor_img[2].sub_(0.406).div_(0.225);

    return {tensor_img, torch::tensor(labels[index], torch::kLong)};
}

// 3. size() Implementation
torch::optional<size_t> ImageFolderDataset::size() const {
    return file_paths.size();
}