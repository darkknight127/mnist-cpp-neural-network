#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <time.h>
#include <math.h>
#include <windows.h>

// constants.cpp contains all the #define blocks required 
// for the program to run, make sure it's imported 
// firstly before any other .cpp file
#include "constants.cpp"

#include "dataset.cpp"
#include "random.cpp"
#include "network.cpp"
#include "forward.cpp"
#include "backward.cpp"
#include "training.cpp"

int main() {
	// Seed for true random values 
	srand((unsigned int)time(NULL));
	
	// Allow UTF-8 in stdout
	SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
    
    Dataset training_dataset = loadMNISTDataset("Mnist/train-images.idx3-ubyte", "Mnist/train-labels.idx1-ubyte");
    if (!training_dataset.datapoints) {
		printf("Error parsing training dataset!");
		return 0;
	}
	
	printf("training_dataset:size=%d, rows=%d, cols=%d\n",
	 training_dataset.size, training_dataset.rows, training_dataset.cols);
	 
	int layer_sizes[] = {
		training_dataset.rows * training_dataset.cols, // Datapoint size
		128, 
		64, 
		10
	};
	int num_hidden_layers = (sizeof(layer_sizes) / sizeof(layer_sizes[0])) - 2; // num_layers - 2
	
	Network net = createNetwork(layer_sizes, num_hidden_layers);
	if (!net.hiddenLayers) {
		printf("Network creation failed!\n");
		freeDataset(&training_dataset);
		return 0;
	}

	train(&net, &training_dataset);
	saveNetwork(&net, "model.bin");
	
	freeDataset(&training_dataset);

	if (WAIT_FOR_USER) {
		printf("\nFinished training, tap Enter to start testing...");
		getchar();
	}
	
	Dataset testing_dataset = loadMNISTDataset("Mnist/t10k-images.idx3-ubyte", "Mnist/t10k-labels.idx1-ubyte");
	if (!testing_dataset.datapoints) {
		printf("Error parsing testing dataset!");
		freeNetwork(&net);
		return 0;
	}
	
	printf("testing_dataset:size=%d, rows=%d, cols=%d\n",
	 testing_dataset.size, testing_dataset.rows, testing_dataset.cols);

	test(&net, &testing_dataset);

	freeNetwork(&net);
	freeDataset(&testing_dataset);

	return 1;
}
