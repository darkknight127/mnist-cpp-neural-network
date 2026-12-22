typedef struct Neuron {
    float *weights;
    float bias;

    int fan_in;
} Neuron;

typedef struct DenseLayer {
    Neuron *neurons;
    float *activations;
    float *deltas;
    float *z_calculated;
    int num_neurons;
} DenseLayer;

typedef struct InputLayer {
    float *values;
    int size;
} InputLayer;

typedef struct Network {
    InputLayer inputLayer;
    DenseLayer outputLayer;

    DenseLayer *hiddenLayers;
    int num_hidden_layers;
} Network;

void freeDenseLayer(DenseLayer *layer) {
    if (!layer)
        return;

    if (layer->neurons) {
        for (int j = 0; j < layer->num_neurons; j++)
            free(layer->neurons[j].weights);
    }
    
    free(layer->neurons);
    free(layer->activations);
    free(layer->deltas);
    free(layer->z_calculated);

    *layer = (DenseLayer){0};
}

void freeNetwork(Network *net) {
    if (!net)
        return;
    
    free(net->inputLayer.values);
    freeDenseLayer(&net->outputLayer);

    if (net->hiddenLayers) {
        for (int i = 0; i < net->num_hidden_layers; i++)
            freeDenseLayer(&net->hiddenLayers[i]);
    }
    
    free(net->hiddenLayers);
    *net = (Network){0};
}

// fan_in stands for weights_in/connections incoming to each neuron in the layer
int initDenseLayer(DenseLayer *layer, int num_neurons, int fan_in) {
    if (!layer || num_neurons <= 0 || fan_in <= 0)
        return 0;

    layer->neurons = (Neuron*)calloc(num_neurons, sizeof(Neuron));
    if (!layer->neurons) {
        printf("Failed to allocate memory for dense layer neurons!");
        return 0;
    }

    layer->num_neurons = num_neurons;

    layer->activations = (float*)malloc(num_neurons * sizeof(float));
    if (!layer->activations) {
        printf("Failed to allocate memory for dense layer activations!");
        freeDenseLayer(layer);
        return 0;
    }
    
    layer->deltas = (float*)malloc(num_neurons * sizeof(float));
    if (!layer->deltas) {
        printf("Failed to allocate memory for dense layer deltas!");
        freeDenseLayer(layer);
        return 0;
    }

    layer->z_calculated = (float*)malloc(num_neurons * sizeof(float));
    if (!layer->z_calculated) {
        printf("Failed to allocate memory for dense layer z_calculated!");
        freeDenseLayer(layer);
        return 0;
    }

    for (int i = 0; i < num_neurons; i++) {
        Neuron *neuron = &layer->neurons[i];

    	neuron->weights = (float*)malloc(fan_in * sizeof(float));

        if (!neuron->weights) {            
            printf("Failed to allocate memory for weights for dense layer neuron %d!", i);
            freeDenseLayer(layer);
            return 0;
        }

    	for (int j = 0; j < fan_in; j++)
    		neuron->weights[j] = he_init(fan_in);
		
        neuron->fan_in = fan_in;

        // No need to set the bias value to 0, because it's set by calloc
		// neuron->bias = 0.0f;
	}

    return 1;
}

int initInputLayer(InputLayer *layer, int size) {
    if (!layer || size <= 0)
        return 0;

    layer->values = (float*)malloc(size * sizeof(float));

    if (!layer->values) {
        printf("Failed to allocate memory for values for input layer!");
        return 0;
    }

    layer->size = size;
    return 1;
}

void displayOutputLayer(DenseLayer *layer) {
	int idxMax = 0;

    for (int i = 0; i < layer->num_neurons; i++) {
        if (layer->activations[i] > layer->activations[idxMax])
            idxMax = i;
    }
    
    for (int i = 0; i < layer->num_neurons; i++) {
    	int bar_length = layer->activations[idxMax] > 0
            ? (int)(layer->activations[i] / layer->activations[idxMax] * 50)
            : 0;
            
        printf("%d: ", i);
        
        for (int j = 0; j < bar_length; j++)
            printf("\u2588");
        
        printf(" %f%\n", layer->activations[i] * 100);
    }
    
    // idxMax, because the index corresponds to the label 
	// ex: idx 0 corresponds to label 0, etc ...
    printf("Predicted label: %d\n", idxMax);
}

Network createNetwork(const int *layers, int num_hidden_layers) {
	if (!layers || num_hidden_layers < 1)
        return (Network){0};

    for (int i = 0; i < num_hidden_layers + 2; i++) {
        if (layers[i] <= 0)
            return (Network){0};
    }

    Network net = {0};

    // I'm using calloc to auto-initialize the whole element
    net.hiddenLayers = (DenseLayer*)calloc(num_hidden_layers, sizeof(DenseLayer));
    if (!net.hiddenLayers) {
        printf("Failed to allocate memory for hidden layers!");
        return (Network){0};
    }

    net.num_hidden_layers = num_hidden_layers;
        
    if (!initInputLayer(&net.inputLayer, layers[0])) {
        printf("Failed to initialize input layer!");
    	freeNetwork(&net);
    	return (Network){0};
	}
	
	for (int i = 0; i < net.num_hidden_layers; i++) {
        if (!initDenseLayer(&net.hiddenLayers[i], layers[i + 1], layers[i])) {
            printf("Failed to initialize dense layer %d!", i);
            freeNetwork(&net);
            return (Network){0};
        }
    }
    
    if (!initDenseLayer(&net.outputLayer, layers[num_hidden_layers + 1], layers[num_hidden_layers])) {
        printf("Failed to initialize output layer!");
        freeNetwork(&net);
        return (Network){0};
    }
    
    return net;
}

// Assumes you include the file extension .bin in the file_path
void saveNetwork(Network *net, const char *model_path) {
	if (!net)
		return;
	
	if (!model_path) {
		printf("Please provide a valid model path!");
		return;
	}
	
	FILE *model_bin = fopen(model_path, "wb");
	if (!model_bin) {
		printf("Failed to open the model binary file!");
		return;
	}
			
	if (fwrite(&MODEL_BIN_MAGIC, sizeof(MODEL_BIN_MAGIC), 1, model_bin) != 1) {
		printf("Failed to write model binary magic number!");
		fclose(model_bin);
        return;
	}
	
	uint32_t num_hidden_layers = (uint32_t)net->num_hidden_layers, input_layer_size = (uint32_t)net->inputLayer.size, 
		output_layer_size = (uint32_t)net->outputLayer.num_neurons;

	if (fwrite(&num_hidden_layers, sizeof(num_hidden_layers), 1, model_bin) != 1) {
		printf("Failed to write model num_hidden_layers!");
		fclose(model_bin);
        return;
	} 
	
	if (fwrite(&input_layer_size, sizeof(input_layer_size), 1, model_bin) != 1) {
		printf("Failed to write model input layer size!");
		fclose(model_bin);
        return;
	}
	
	if (fwrite(&output_layer_size, sizeof(output_layer_size), 1, model_bin) != 1) {
		printf("Failed to write model output layer num_neurons!");
		fclose(model_bin);
        return;
	}
	
	for (int i = 0; i < net->num_hidden_layers; i++) {
		uint32_t hidden_layer_size = (uint32_t)net->hiddenLayers[i].num_neurons;
		
		if (fwrite(&hidden_layer_size, sizeof(hidden_layer_size), 1, model_bin) != 1) {
			printf("Failed to write model hidden layer %d num_neurons!", i);
			fclose(model_bin);
            return;
		}
	}
	
	for (int i = 0; i < net->num_hidden_layers; i++) {
		for (int j = 0; j < net->hiddenLayers[i].num_neurons; j++) {
			Neuron *currentNeuron = &net->hiddenLayers[i].neurons[j];
			
			if (fwrite(currentNeuron->weights, sizeof(*currentNeuron->weights), currentNeuron->fan_in, model_bin) != currentNeuron->fan_in) {
				printf("Failed to write hidden layer %d neuron %d weights!", i, j);
				fclose(model_bin);
                return;
			}
			
			if (fwrite(&currentNeuron->bias, sizeof(currentNeuron->bias), 1, model_bin) != 1) {
				printf("Failed to write hidden layer %d neuron %d bias!", i, j);
				fclose(model_bin);
                return;
			}
		}
	}
	
	for (int i = 0; i < net->outputLayer.num_neurons; i++) {
		Neuron *currentNeuron = &net->outputLayer.neurons[i];
		
		if (fwrite(currentNeuron->weights, sizeof(*currentNeuron->weights), currentNeuron->fan_in, model_bin) != currentNeuron->fan_in) {
			printf("Failed to write output layer neuron %d weights!", i);
			fclose(model_bin);
            return;
		}
		
		if (fwrite(&currentNeuron->bias, sizeof(currentNeuron->bias), 1, model_bin) != 1) {
			printf("Failed to write output layer neuron %d bias!", i);
			fclose(model_bin);
            return;
		}
	}
	
    fclose(model_bin);
}

Network loadNetwork(const char *model_path) {
	if (!model_path) {
		printf("Please provide a valid model path!");
		return (Network){0};
	}
	
	FILE *model_bin = fopen(model_path, "rb");
	if (!model_bin) {
		printf("Failed to open the model binary file!");
		return (Network){0};
	}
	
	// Access the first 4 values in header
	// Containing the magic number, number of hidden layers, input/output layer size, 
	// and the 5th value is respective hidden layers size
	
	uint32_t header[4];
	if (fread(header, sizeof(uint32_t), 4, model_bin) != 4) {
		printf("Failed to read model binary header!");
		fclose(model_bin);
		return (Network){0};
	}
	
	if (header[0] != MODEL_BIN_MAGIC) {
		printf("Invalid model binary magic number!");
		fclose(model_bin);
		return (Network){0};
	}
	
	int num_hidden_layers = (int)header[1], 
		input_layer_size = (int)header[2], output_layer_size = (int)header[3];
		
	if (num_hidden_layers > NUM_HIDDEN_LAYERS_MAX) {
		printf("Invalid model binary, the number of hidden layers exceeds the maximum allowed number of hidden layers!");
		fclose(model_bin);
		return (Network){0};
	}
	
	uint32_t *hidden_layers_sizes = (uint32_t*)malloc(num_hidden_layers * sizeof(*hidden_layers_sizes));
	if (!hidden_layers_sizes) {
		printf("Failed to allocate memory for hidden layers sizes!");
		fclose(model_bin);
		return (Network){0};
	}
	
	if (fread(hidden_layers_sizes, sizeof(*hidden_layers_sizes), num_hidden_layers, model_bin) != num_hidden_layers) {
		printf("Failed to read model binary hidden layers size!");
		fclose(model_bin);
		return (Network){0};
	}
	
	
	int *layer_sizes = (int*)malloc((num_hidden_layers + 2) * sizeof(*layer_sizes));
	if (!layer_sizes) {
		printf("Failed to allocate memory for layer sizes!");
		fclose(model_bin);
		return (Network){0};
	}
	
	layer_sizes[0] = input_layer_size;
	
	for (int i = 0; i < num_hidden_layers; i++)
		layer_sizes[i + 1] = (int)hidden_layers_sizes[i];
		
	layer_sizes[num_hidden_layers + 1] = output_layer_size;
	
	Network net = createNetwork(layer_sizes, num_hidden_layers);
	
	for (int i = 0; i < net.num_hidden_layers; i++) {
		for (int j = 0; j < net.hiddenLayers[i].num_neurons; j++) {
			Neuron *currentNeuron = &net.hiddenLayers[i].neurons[j];
			
			if (fread(currentNeuron->weights, sizeof(*currentNeuron->weights), currentNeuron->fan_in, model_bin) != currentNeuron->fan_in) {
				printf("Failed to read hidden layer %d neuron %d weights!", i, j);
				freeNetwork(&net);
				fclose(model_bin);
				return (Network){0};
			} 

			if (fread(&currentNeuron->bias, sizeof(currentNeuron->bias), 1, model_bin) != 1) {
				printf("Failed to read hidden layer %d neuron %d bias!", i, j);
				freeNetwork(&net);
				fclose(model_bin);
				return (Network){0};
			}
		}
	}
	
	for (int i = 0; i < net.outputLayer.num_neurons; i++) {
		Neuron *currentNeuron = &net.outputLayer.neurons[i];
		
		if (fread(currentNeuron->weights, sizeof(*currentNeuron->weights), currentNeuron->fan_in, model_bin) != currentNeuron->fan_in) {
			printf("Failed to read output layer neuron %d weights!", i);
			freeNetwork(&net);
			fclose(model_bin);
			return (Network){0};
		} 

		if (fread(&currentNeuron->bias, sizeof(currentNeuron->bias), 1, model_bin) != 1) {
			printf("Failed to read output layer neuron %d bias!", i);
			freeNetwork(&net);
			fclose(model_bin);
			return (Network){0};
		}
	}
	
	fclose(model_bin);
	return net;
}
