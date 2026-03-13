#include <torch/torch.h>
#include "network.hpp"
#include "image.hpp"
#include <iostream>
#include <vector>
#include <fstream>
#include <filesystem>

int main() {
	torch::Device device(torch::kCPU);
	if (torch::cuda::is_available()) {
		device = torch::Device(torch::kCUDA);
		std::cout << "Training on GPU" << std::endl;
	}

	DeerNet model;
	model->to(device);

	auto dataset = Cifar10Dataset("../data").map(torch::data::transforms::Stack<>());
	auto loader = torch::data::make_data_loader<torch::data::samplers::RandomSampler>(
		std::move(dataset),
		torch::data::DataLoaderOptions().batch_size(64).workers(2)
	);

	torch::optim::Adam optimizer(model->parameters(), torch::optim::AdamOptions(1e-4));
	auto criterion = torch::nn::CrossEntropyLoss();

	for (int epoch = 1; epoch <= 10; ++epoch) {
		float total_loss = 0.0;
		int batch_count = 0;

		for (auto& batch : *loader) {
			auto data = batch.data.to(device);
			auto target = batch.target.to(device);

			optimizer.zero_grad();
			auto output = model->forward(data);
			auto loss = criterion(output, target);
			loss.backward();
			optimizer.step();

			total_loss += loss.item<float>();
			batch_count++;
		}
		std::cout << "Epoch: " << epoch << " | Loss: " << (total_loss / batch_count) << std::endl;
	}

	return 0;
}