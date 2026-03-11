#pragma once

#include <torch/torch.h>
#include <opencv2/opencv.hpp>
#include <filesystem>
#include <vector>
#include <string>

namespace fs = std::filesystem;

class ImageFolderDataset : public torch::data::Dataset<ImageFolderDataset> {
private:
    std::vector<std::string> file_paths;
    std::vector<int> labels;
    int num_classes = 0;

public:
    ImageFolderDataset(const std::string& root_dir);

    // 3. The get() function (called by multiple threads during training)
    torch::data::Example<> get(size_t index) override;

    torch::optional<size_t> size() const override;
};