#include <torch/torch.h>
#include "network.hpp"
#include "image.hpp"
#include <iostream>
#include <chrono>

int main() {
	at::set_num_threads(12);
	at::set_num_interop_threads(12);

	auto train_dataset = Cifar10Dataset("../data", true).map(torch::data::transforms::Stack<>());
	auto test_dataset = Cifar10Dataset("../data", false).map(torch::data::transforms::Stack<>());

	auto train_loader = torch::data::make_data_loader<torch::data::samplers::RandomSampler>(
		std::move(train_dataset),
		torch::data::DataLoaderOptions().batch_size(128).workers(0)
	);

	auto test_loader = torch::data::make_data_loader<torch::data::samplers::SequentialSampler>(
		std::move(test_dataset),
		torch::data::DataLoaderOptions().batch_size(128).workers(0)
	);

	DeerNet model;

	torch::optim::Adam optimizer(model->parameters(),
		torch::optim::AdamOptions(1e-3).weight_decay(1e-4)
	);
	auto criterion = torch::nn::CrossEntropyLoss();

	std::cout << "Starting training loop..." << std::endl;

	for (int epoch = 0; epoch < 10; epoch++) {
		model->train();
		float running_loss = 0.0;
		int batch_count = 0;

		auto start_time = std::chrono::high_resolution_clock::now();

		for (auto& batch : *train_loader) {
			// Memory Optimization: ChannelsLast (NHWC) is CRITICAL for AVX2 CPU speed
			auto data = batch.data.to(torch::MemoryFormat::ChannelsLast);
			auto target = batch.target.reshape({-1});

			optimizer.zero_grad();

			// Forward pass (Remember: Resize to 224x224 happens inside here!)
			auto output = model->forward(data);

			auto loss = criterion(output, target);
			loss.backward();
			optimizer.step();

			running_loss += loss.item<float>();
			batch_count++;

			// Print progress every 100 batches to know it hasn't frozen
			if (batch_count % 100 == 0) {
				std::cout << "\rEpoch " << epoch << " | Batch: " << batch_count << " | Loss: " << (running_loss / batch_count) << std::flush;
			}
		}

		auto end_time = std::chrono::high_resolution_clock::now();
		std::chrono::duration<double> elapsed = end_time - start_time;

		std::cout << "\rEpoch " << epoch << " completed in " << elapsed.count() << "s | Avg Loss: " << (running_loss / batch_count) << std::endl;

		model->eval();
		torch::NoGradGuard no_grad; // CRITICAL: Turns off gradient history to save massive RAM during testing

		int64_t correct = 0;
		int64_t total = 0;

		for (auto& batch : *test_loader) {
			auto data = batch.data.to(torch::MemoryFormat::ChannelsLast);
			auto target = batch.target.reshape({-1});

			auto output = model->forward(data);
			auto prediction = output.argmax(1);

			correct += prediction.eq(target).sum().item<int64_t>();
			total += data.size(0);
		}

		std::cout << ">>> Test Accuracy: " << (100.0 * correct / total) << "%\n" << std::endl;
	}

	return 0;
}