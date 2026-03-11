#include <network.hpp>
#include <image.hpp>
#include <torch/script.h>
#include <opencv2/opencv.hpp>

int main(){
	// std::cout << "This is not a test, this is rocknroll!!!";


	torch::Device device(torch::cuda::is_available() ? torch::kCUDA : torch::kCPU);

	std::string dataset_path = "/path/to/imagenet/train";

	// Initialize custom dataset and apply Stack transform to create batches
	auto dataset = ImageFolderDataset(dataset_path)
					.map(torch::data::transforms::Stack<>());

	// CRITICAL: Use workers(8) or more for ImageNet to decode JPEGs on multiple CPU threads
	auto data_loader = torch::data::make_data_loader<torch::data::samplers::RandomSampler>(
		std::move(dataset),
		torch::data::DataLoaderOptions().batch_size(128).workers(8)
	);

	DeerNet model = DeerNet(); // Assuming you use the ResNet from the previous step
	model->to(device);
	torch::optim::Adam optimizer(model->parameters(), torch::optim::AdamOptions(1e-3));

	// Training Loop
	for (int epoch = 1; epoch <= 90; ++epoch) {
		model->train();
		size_t batch_idx = 0;
		
		for (auto& batch : *data_loader) {
			auto data = batch.data.to(device);
			auto targets = batch.target.to(device);

			optimizer.zero_grad();
			auto output = model->forward(data);
			auto loss = torch::nn::functional::cross_entropy(output, targets);
			loss.backward();
			optimizer.step();

			if (batch_idx++ % 100 == 0) {
				std::cout << "Epoch: " << epoch << " | Batch: " << batch_idx << " | Loss: " << loss.item<float>() << std::endl;
			}
		}
	}
	return 0;
}

float train_epoch(DeerNet& model, 
					torch::data::StatelessDataLoader<torch::data::datasets::MapDataset<torch::data::datasets::MNIST, torch::data::transforms::Stack<>>, torch::data::samplers::RandomSampler>& loader, 
					torch::optim::Optimizer& optimizer, 
					torch::Device device) {

	model->train(); // Set to training mode
	float total_loss = 0;
	int size = 0;

	for (auto& batch : loader) {
		auto data = batch.data.to(device);
		auto targets = batch.target.to(device);

		optimizer.zero_grad();               // Reset gradients
		auto output = model->forward(data);  // Forward pass
		auto loss = torch::nn::functional::cross_entropy(output, targets); // Loss
		
		loss.backward();                     // Backprop
		optimizer.step();                    // Update weights

		total_loss += loss.template item<float>();
		size++;
	}
	return total_loss / size;
}