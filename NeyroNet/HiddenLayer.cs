namespace Neyro.NeyroNet
{
    class HiddenLayer : Layer
    {
        public HiddenLayer(int non, int nonp, NeuronType nt, string type, double dropout = 0.0) :
            base(non, nonp, nt, type)
        {
            dropoutRate = dropout;
        }

        public override void Recognize(Network net, Layer nextLayer)
        {

            ApplyDropout();
            double[] hidden_out = new double[numofneurons];
            for (int i = 0; i < numofneurons; i++)
                hidden_out[i] = neurons[i].Output;
            if (nextLayer != null)
                nextLayer.Data = hidden_out;// передача выходного сигнала на вход след слоя
        }

        public override double[] BackwardPass(double[] gr_sums)
        {
            double[] gr_sum = new double[numofprevneurons];
            for (int j = 0; j < numofprevneurons; j++)
            {
                double sum = 0;
                for (int k = 0; k < numofneurons; k++)
                    if (dropoutMask == null || dropoutMask[k])
                        sum += neurons[k].Weights[j] * neurons[k].Derivative * gr_sums[k];
                gr_sum[j] = sum;
            }
            for (int i = 0; i < numofneurons; i++)
            {
                if (dropoutMask != null && !dropoutMask[i]) continue;
                for (int n = 0; n < numofprevneurons + 1; n++)
                {
                    double deltaw;
                    if (n == 0)
                        deltaw = momentum * lastdeltaweights[i, 0] + learningrate * neurons[i].Derivative * gr_sums[i];
                    else
                        deltaw = momentum * lastdeltaweights[i, n] + learningrate * neurons[i].Inputs[n - 1] * neurons[i].Derivative * gr_sums[i];
                    lastdeltaweights[i, n] = deltaw;
                    neurons[i].Weights[n] += deltaw;
                }
            }
            return gr_sum;


        }


    }
}
