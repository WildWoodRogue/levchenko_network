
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
            return gr_sum;
        }
    }
}
