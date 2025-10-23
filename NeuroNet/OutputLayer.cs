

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
            double[] gr_sum = new double[numofprevneurons + 1];
            return gr_sum;
        }
    }
}
