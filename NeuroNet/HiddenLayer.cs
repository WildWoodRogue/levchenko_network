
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

            for (int j=0; j < numofprevneurons; j++) // цикл вычисление градиентной суммы  суммы j-го нейрона
            {                                        
                double sum = 0;
                for (int k =0; k< numofprevneurons; k++)
                {
                    sum += neurons[k].Weights[j] * neurons[k].Derivative * gr_sums[k]; // через градиентные суммы и производную
                }
                gr_sum[j] = sum;  


            }
            for (int i =0; i< numofneurons; i++) // цикл коррекции синаптических весов
            {
                for (int n=0; n< numofprevneurons + 1; n++)
                {
                    double deltaw;
                    if (n==0) // если порог
                        deltaw = momentum * lastdeltaweights[i,0] + learningrate * neurons[i].Derivative * gr_sum[i];
                    else
                        deltaw = momentum * lastdeltaweights[i,n] + learningrate * neurons[i].Inputs[n - 1] * neurons[i].Derivative * gr_sums[i]; 
                    lastdeltaweights[i,n] = deltaw;
                    neurons[i].Weights[n] += deltaw; // коррекция весов
                }
            }
            return gr_sum;
        }

    }
}

