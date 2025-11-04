
namespace PI_32_2_konevtsov.NeuroNet
{
    class HiddenLayer : Layer
    {
        public HiddenLayer(int non, int nopn, NeuronType nt, string nm_Layer) :
            base (non, nopn, nt, nm_Layer)
        { }

        // прямой проход 
        public override void Recognize(Network net, Layer nextlayer)
        {
            double[] hidden_out = new double[numofneurons];
            for (int i = 0; i < numofneurons; i++)
                hidden_out[i] = neurons[i].Output;
            nextlayer.Data = hidden_out;                     // передача выходного сигнала на вход след слоя
        }

        //обратный проход
        public override double[] BackwardPass(double[] gr_sums)
        {

            double[] gr_sum = new double[numofprevneurons];

            for (int i = 0; i < neurons.Length; i++)
            {
                Neuron neuron = neurons[i];
                double delta = neuron.Derivative * gr_sums[i]; // локальный градиент скрытого слоя

                for (int j = 0; j < numofprevneurons; j++)
                {
                    double dw = learningrate * delta * neuron.Inputs[j] + momentum * lastdeltaweights[i, j + 1];
                    neuron.Weights[j + 1] += dw;
                    lastdeltaweights[i, j + 1] = dw;

                    gr_sum[j] += delta * neuron.Weights[j + 1]; // градиент для следующего предыдущего слоя
                }

                // смещение (bias)
                double dw0 = learningrate * delta + momentum * lastdeltaweights[i, 0];
                neuron.Weights[0] += dw0;
                lastdeltaweights[i, 0] = dw0;
            }

            return gr_sum;
        }

    }
}

