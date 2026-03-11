#include <network.hpp>

DeerNetImpl::DeerNetImpl(){
	// Block 1
	conv1_1 = register_module("conv1_1", torch::nn::Conv2d(torch::nn::Conv2dOptions(3, 64, 7).stride(2))); // 224 -> 112
	bn1_1 = register_module("bn1_1", torch::nn::BatchNorm2d(64));
	pool1 = register_module("pool1", torch::nn::MaxPool2d(torch::nn::MaxPool2dOptions(2).stride(2))); // 112 -> 56

	// Block 2
	conv2_1 = register_module("conv2_1", torch::nn::Conv2d(torch::nn::Conv2dOptions(64, 64, 3))); // 56 -> 56
	bn2_1 = register_module("bn2_1", torch::nn::BatchNorm2d(64));
	// conv2_3 = register_module("conv2_3", torch::nn::Conv2d(torch::nn::Conv2dOptions(128, 128, 3).padding(1)));
	pool2 = register_module("pool2", torch::nn::MaxPool2d(torch::nn::MaxPool2dOptions(2).stride(2))); // 56 -> 28

	// Block 3
	conv3_1 = register_module("conv3_1", torch::nn::Conv2d(torch::nn::Conv2dOptions(64, 128, 3))); // 28 -> 28
	bn3_1 = register_module("bn3_1", torch::nn::BatchNorm2d(128));
	pool3 = register_module("pool3", torch::nn::MaxPool2d(torch::nn::MaxPool2dOptions(2).stride(2))); // 28 -> 14

	// Block 4
	conv4_1 = register_module("conv4_1", torch::nn::Conv2d(torch::nn::Conv2dOptions(128, 256, 3))); // 14 -> 14
	bn4_1 = register_module("bn4_1", torch::nn::BatchNorm2d(256));
	pool4 = register_module("pool4", torch::nn::MaxPool2d(torch::nn::MaxPool2dOptions(2).stride(2))); // 14 -> 7

	// Block 5
	conv5_1 = register_module("conv5_1", torch::nn::Conv2d(torch::nn::Conv2dOptions(256, 512, 3))); // 7 -> 7
	bn5_1 = register_module("bn5_1", torch::nn::BatchNorm2d(512));
	pool5 = register_module("global_pool", torch::nn::AdaptiveAvgPool2d(torch::nn::AdaptiveAvgPool2dOptions({1, 1}))); // 7 -> 1

	// Output
	out = register_module("out", torch::nn::Linear(512, 1000));
}

torch::Tensor DeerNetImpl::forward(torch::Tensor x) {

	x = conv1_1(x);
	x = bn1_1(x);
	x = torch::relu(x);
	// x = torch::relu(conv1_2(x));
	x = pool1(x);

	x = conv2_1(x);
	x = bn2_1(x);
	x = torch::relu(x);
	// torch::Tensor x2 = torch::relu(conv2_2(x));
	// x = torch::relu(conv2_3(x2) + x);
	x = pool2(x);

	x = conv3_1(x);
	x = bn3_1(x);
	x = torch::relu(x);
	// x2 = x;
	// x = torch::relu(conv3_3(x2) + x);
	x = pool3(x);

	x = conv4_1(x);
	x = bn4_1(x);
	x = torch::relu(x);
	x = pool4(x);

	x = conv5_1(x);
	x = bn5_1(x);
	x = torch::relu(x);
	x = pool5(x);

	x = x.view({x.size(0), -1});

	x = out(x);
	return x;
}