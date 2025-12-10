
using System.Runtime.Remoting;

namespace Neyro.NeyroNet
{
    class OutputLayer : Layer
    {
        public OutputLayer(int non, int nonp, NeuronType nt, string type, double dropout = 0.0) :
            base(non, nonp, nt, type)
        { dropoutRate = dropout; }

        public override void Recognize(Network net, Layer nextLayer)
        {
            //ApplyDropout();
            double e_sum = 0;
            for (int i = 0; i < neurons.Length; i++)
                //if (dropoutMask[i])
                    e_sum += neurons[i].Output;

            for (int i = 0; i < neurons.Length; i++)
                net.Fact[i] = neurons[i].Output / e_sum;
            //net.Fact[i] = (dropoutMask[i] ? neurons[i].Output / (1 - dropoutRate) : 0) / e_sum;
        }

        public override double[] BackwardPass(double[] errors)
        {
            double[] gr_sum = new double[numofprevneurons + 1];
            for (int j = 0; j < numofprevneurons+1; j++)
            {
                double sum = 0;
                for (int k = 0; k < numofneurons; k++)
                    if (dropoutMask == null || dropoutMask[k])
                        sum += neurons[k].Weights[j] * errors[k];
                gr_sum[j] = sum;
            }
            for (int i = 0; i < numofneurons; i++)
            {
                if (dropoutMask != null && !dropoutMask[i]) continue;
                for (int n = 0; n < numofprevneurons + 1; n++)
                {
                    double deltaw;
                    if (n == 0)//esli porog
                        deltaw = momentum * lastdeltaweights[i, 0] + learningrate * errors[i];
                    else
                        deltaw = momentum * lastdeltaweights[i, n] + learningrate * neurons[i].Inputs[n - 1] * errors[i];
                    lastdeltaweights[i, n] = deltaw;
                    neurons[i].Weights[n] += deltaw;//korecti9 wesov
                }
            }
            return gr_sum;

        }
    }
}
