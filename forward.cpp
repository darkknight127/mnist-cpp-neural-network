float relu(float x) {
	return x < 0 ? 0.0f : x;
}

void softmax(float *values, int values_count) {
	float max = values[0];
    for (int i = 1; i < values_count; i++) {
        if (values[i] > max)
            max = values[i];
    }

	float sum = 0.0f;

	for (int i = 0; i < values_count; i++) {
		values[i] = expf(values[i] - max);
		sum += values[i];
	}

	for (int i = 0; i < values_count; i++)
		values[i] /= sum;
}

float calculateNeuronActivation(const Neuron *neuron, const float *values) {
	float result = 0;
	for (int i = 0; i < neuron->fan_in; i++) {
		result += neuron->weights[i] * values[i];
	}
	return result + neuron->bias;
}

void calculateDenseLayerActivation(DenseLayer *ds, const float *values, bool applyRelu) {
	for (int i = 0; i < ds->num_neurons; i++) {
		float res = calculateNeuronActivation(&ds->neurons[i], values);

		ds->z_calculated[i] = res;
		ds->activations[i] = applyRelu ? relu(res) : res;
	}
}

void populateInputLayer(InputLayer *layer, const Datapoint *dp) {
	for (int i = 0; i < layer->size; i++)
		layer->values[i] = dp->data[i];
}

void feedForward(Network *net, const Datapoint *dp) {
	// Start by populating the input layer 
	// and feeding it into the first hidden layer
	populateInputLayer(&net->inputLayer, dp);
	calculateDenseLayerActivation(&net->hiddenLayers[0], net->inputLayer.values, true); // Applu ReLU
	
	for (int i = 1; i < net->num_hidden_layers; i++) {
		calculateDenseLayerActivation(&net->hiddenLayers[i], net->hiddenLayers[i - 1].activations, true); // Applu ReLU
	}
	
	// End by feeding the last hidden layer into the output layer
	// With applyRelu = 0, to skip ReLU
	calculateDenseLayerActivation(&net->outputLayer, 
		net->hiddenLayers[net->num_hidden_layers - 1].activations, false); // Don't applu ReLU for the output layer

	// Convert the activation values into probabilities for the outputLayer
	softmax(net->outputLayer.activations, net->outputLayer.num_neurons);
}
