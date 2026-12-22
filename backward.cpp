float calculateError(float probability, float expectedProbability) {
    return expectedProbability * -logf(probability);
}

float relu_deriv(float x) {
	return x <= 0 ? 0 : 1;
}

void calculateOutputLayerDeltas(Network *net, int expectedLabel) {
	DenseLayer *outputLayer = &net->outputLayer;
		
	// Loss to outputLayer
    for (int i = 0; i < outputLayer->num_neurons; i++) {
	    	
    	// The math was done on paper to reach this formula
    	float dLdz = outputLayer->activations[i] - (i == expectedLabel);
		outputLayer->deltas[i] = dLdz;
	}
}

// Assumes you've already ran calculateOutputLayerDeltas(&net)
void updateOutputLayerParameters(Network *net) {
	DenseLayer *outputLayer = &net->outputLayer;
	
	// Get activations from the previous layer (last hidden layer, exists at index num_hidden_layers - 1)
	float *values_in = net->hiddenLayers[net->num_hidden_layers - 1].activations;
	
	for (int i = 0; i < outputLayer->num_neurons; i++) {
		Neuron *currentNeuron = &outputLayer->neurons[i];
		
		
	    for (int j = 0; j < currentNeuron->fan_in; j++) {
	    	currentNeuron->weights[j] -= LEARNING_RATE * outputLayer->deltas[i] * values_in[j];
		}
		
		currentNeuron->bias -= LEARNING_RATE * outputLayer->deltas[i];
	}
}

void calculateHiddenLayerDeltas(Network *net) {
	int last_hidden_layer_idx = net->num_hidden_layers - 1;
	
	for (int i = last_hidden_layer_idx; i >= 0; i--) {
		DenseLayer *currentLayer = &net->hiddenLayers[i];
		DenseLayer *nextLayer = i == last_hidden_layer_idx ? &net->outputLayer : &net->hiddenLayers[i + 1];
		
		for (int j = 0; j < currentLayer->num_neurons; j++) {
			Neuron *currentNeuron = &currentLayer->neurons[j];
			
			float dLdz = 0;
			for (int k = 0; k < nextLayer->num_neurons; k++) {
				dLdz += nextLayer->deltas[k] * nextLayer->neurons[k].weights[j];
			}
			
			dLdz *= relu_deriv(currentLayer->z_calculated[j]);
			currentLayer->deltas[j] = dLdz;
		}
	}
}

// Assumes you've already ran calculateHiddenLayerDeltas(&net)
void updateHiddenLayersDeltas(Network *net) {
	for (int i = 0; i < net->num_hidden_layers; i++) {
		DenseLayer *currentLayer = &net->hiddenLayers[i];
		float *values_in = i == 0 ? net->inputLayer.values : net->hiddenLayers[i - 1].activations;
		
		for (int j = 0; j < currentLayer->num_neurons; j++) {
			Neuron *currentNeuron = &currentLayer->neurons[j];
			
			
			for (int k = 0; k < currentNeuron->fan_in; k++) {
		    	currentNeuron->weights[k] -= LEARNING_RATE * currentLayer->deltas[j] * values_in[k];
			}
			
			currentNeuron->bias -= LEARNING_RATE * currentLayer->deltas[j];
		}
	}
}

void feedBackward(Network *net, int expectedLabel) {
	calculateOutputLayerDeltas(net, expectedLabel);
	calculateHiddenLayerDeltas(net);

	updateOutputLayerParameters(net);
	updateHiddenLayersDeltas(net);
}
