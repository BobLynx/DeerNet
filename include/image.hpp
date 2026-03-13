#pragma once

#include <torch/torch.h>
#include <filesystem>
#include <fstream>
#include <vector>
#include <string>

class Cifar10Dataset : public torch::data::datasets::Dataset<Cifar10Dataset> {
	torch::Tensor images;
	torch::Tensor targets;

public:
	Cifar10Dataset(const std::string& data_dir) {
		std::vector<torch::Tensor> imgs, tgts;
		for (const auto& entry : std::filesystem::directory_iterator(data_dir)) {
			if (entry.path().extension() == ".bin") {
				load_file(entry.path().string(), imgs, tgts);
			}
		}
		images = torch::cat(imgs, 0);
		targets = torch::cat(tgts, 0);
	}

	void load_file(const std::string& path, std::vector<torch::Tensor>& imgs, std::vector<torch::Tensor>& tgts) {
		std::ifstream file(path, std::ios::binary);
		std::vector<uint8_t> buffer(3073);
		while (file.read(reinterpret_cast<char*>(buffer.data()), 3073)) {
			// Create a 1D tensor of shape {1}
			tgts.push_back(torch::tensor({static_cast<int64_t>(buffer[0])}));

			// Create a 3D tensor {3, 32, 32} and unsqueeze it to {1, 3, 32, 32}
			auto img = torch::from_blob(buffer.data() + 1, {3, 32, 32}, torch::kUInt8).clone();
			imgs.push_back(img.unsqueeze(0));
		}
	}

	torch::data::Example<> get(size_t index) override {
		auto img = images[index].to(torch::kFloat32).div(255.0);
		img = torch::nn::functional::interpolate(
			img.unsqueeze(0),
			torch::nn::functional::InterpolateFuncOptions()
			.size(std::vector<int64_t>{224, 224})
			.mode(torch::kBilinear)
			.align_corners(false)
		).squeeze(0);
		return {img, targets[index]};
	}

	torch::optional<size_t> size() const override {
		return images.size(0);
	}
};
