#include <network.hpp>

DeerNetImpl::DeerNetImpl(){
	// Block 1
	block1 = register_module("block1", torch::nn::Sequential(
		torch::nn::Conv2d(torch::nn::Conv2dOptions(3, 64, 7).stride(2).padding(2)), // 224 -> 112
		torch::nn::BatchNorm2d(64),
		torch::nn::ReLU(),
		torch::nn::MaxPool2d(torch::nn::MaxPool2dOptions(2).stride(2)) // 112 -> 56
	));

	// Block 2
	block2 = register_module("block2", torch::nn::Sequential(
		torch::nn::Conv2d(torch::nn::Conv2dOptions(64, 64, 3).padding(1)), // 56 -> 56
		torch::nn::BatchNorm2d(64),
		torch::nn::ReLU(),
		torch::nn::MaxPool2d(torch::nn::MaxPool2dOptions(2).stride(2)) // 56 -> 28
	));

	// Block 3
	block3 = register_module("block3", torch::nn::Sequential(
		torch::nn::Conv2d(torch::nn::Conv2dOptions(64, 128, 3).padding(1)), // 28 -> 28
		torch::nn::BatchNorm2d(128),
		torch::nn::ReLU(),
		torch::nn::MaxPool2d(torch::nn::MaxPool2dOptions(2).stride(2)) // 28 -> 14
	));

	// Block 4
	block4 = register_module("block4", torch::nn::Sequential(
		torch::nn::Conv2d(torch::nn::Conv2dOptions(128, 256, 3).padding(1)), // 14 -> 14
		torch::nn::BatchNorm2d(256),
		torch::nn::ReLU(),
		torch::nn::MaxPool2d(torch::nn::MaxPool2dOptions(2).stride(2)) // 14 -> 7
	));

	// Block 5
	block5 = register_module("block5", torch::nn::Sequential(
		torch::nn::Conv2d(torch::nn::Conv2dOptions(256, 512, 3).padding(1)), // 14 -> 14
		torch::nn::BatchNorm2d(512),
		torch::nn::ReLU(),
		torch::nn::AdaptiveAvgPool2d(torch::nn::AdaptiveAvgPool2dOptions({1,1})) // 14 -> 7
	));

	// Output
	out = register_module("out", torch::nn::Linear(512, 10));
}

torch::Tensor DeerNetImpl::forward(torch::Tensor x) {

	x = torch::nn::functional::interpolate(
		x,
		torch::nn::functional::InterpolateFuncOptions()
		.size(std::vector<int64_t>{224, 224})
		.mode(torch::kBilinear)
		.align_corners(false)
	);

	x = block1->forward(x);
	x = block2->forward(x);
	x = block3->forward(x);
	x = block4->forward(x);
	x = block5->forward(x);

	x = x.view({x.size(0), -1});

	x = out(x);
	return x;
}