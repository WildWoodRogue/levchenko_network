

namespace PI_32_2_konevtsov.NeuroNet
{
    class OutputLayer : Layer
    {
        public OutputLayer(int non, int nopn, NeuronType nt, string nm_Layer) :
            base(non, nopn, nt, nm_Layer)
        { }

        // прямой проход 
        public override void Recognize(Network net, Layer nextlayer)
        {
            double e_sum = 0;
            for (int i = 0; i < neurons.Length; i++)
                e_sum += neurons[i].Output;

            for (int i = 0; i < neurons.Length; i++)
                net.Fact[i] = neurons[i].Output / e_sum;
        }


        // обратный проход
        public override double[] BackwardPass(double[] errors)
        {
            double[] gr_sum = new double[numofprevneurons]; // для предыдущего слоя

            for (int i = 0; i < neurons.Length; i++)
            {
                Neuron neuron = neurons[i];

                // softmax + cross-entropy: производная = output - target
                double delta = errors[i]; // уже передаётся как (desired - actual)

                // корректировка весов с учетом learning rate и momentum
                for (int j = 0; j < numofprevneurons; j++)
                {
                    double dw = learningrate * delta * neuron.Inputs[j] + momentum * lastdeltaweights[i, j + 1];
                    neuron.Weights[j + 1] += dw;
                    lastdeltaweights[i, j + 1] = dw;

                    gr_sum[j] += delta * neuron.Weights[j + 1]; // накопление градиента для предыдущего слоя
                }

                // смещение (bias)
                double dw0 = learningrate * delta + momentum * lastdeltaweights[i, 0];
                neuron.Weights[0] += dw0;
                lastdeltaweights[i, 0] = dw0;
            }

            return gr_sum; // передаём градиенты для предыдущего слоя
        }


    }
}
