#pragma once

#include <torch/torch.h>
#include <filesystem>
#include <fstream>
#include <vector>
#include <string>
#include <iostream>

class Cifar10Dataset : public torch::data::datasets::Dataset<Cifar10Dataset> {
	torch::Tensor images;
	torch::Tensor targets;

public:
	Cifar10Dataset(const std::string& data_dir, bool train) {
		std::vector<torch::Tensor> imgs, tgts;

		for (const auto& entry : std::filesystem::directory_iterator(data_dir)) {
			std::string path = entry.path().string();
			std::string filename = entry.path().filename().string();

			bool is_data_batch = filename.find("data_batch") != std::string::npos;
			bool is_test_batch = filename.find("test_batch") != std::string::npos;

			if (train && is_data_batch) {
				load_file(path, imgs, tgts);
			} else if (!train && is_test_batch) {
				load_file(path, imgs, tgts);
			}
		}

		if (imgs.empty()) {
			throw std::runtime_error("No images.");
		}

		images = torch::cat(imgs, 0);
		targets = torch::cat(tgts, 0);
		
		std::cout << "Loaded " << images.size(0) << " images for " << (train ? "Training" : "Testing") << std::endl;
	}

	void load_file(const std::string& path, std::vector<torch::Tensor>& imgs, std::vector<torch::Tensor>& tgts) {
		std::ifstream file(path, std::ios::binary);
		std::vector<uint8_t> buffer(3073);
		while (file.read(reinterpret_cast<char*>(buffer.data()), 3073)) {
			// Label is first byte
			tgts.push_back(torch::tensor({static_cast<int64_t>(buffer[0])}));

			// Image is 32*32*3 bytes
			auto img = torch::from_blob(buffer.data() + 1, {3, 32, 32}, torch::kUInt8).clone();

			// THE FIX: unsqueeze(0) makes it {1, 3, 32, 32} so torch::cat stacks them correctly into {N, 3, 32, 32}
			imgs.push_back(img.unsqueeze(0));
		}
	}

	torch::data::Example<> get(size_t index) override {
		// Return raw 32x32 image as Float
		auto img = images[index].to(torch::kFloat32).div(255.0);

		// Normalize using ImageNet or CIFAR-10 stats
		auto mean = torch::tensor({0.485, 0.456, 0.406}).view({3, 1, 1});
		auto std = torch::tensor({0.229, 0.224, 0.225}).view({3, 1, 1});
		img = (img - mean) / std;

		return {img, targets[index].reshape({})};
	}

	torch::optional<size_t> size() const override { return images.size(0); }
};