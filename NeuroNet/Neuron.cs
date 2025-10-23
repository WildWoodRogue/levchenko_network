using static System.Math;


namespace PI_32_2_konevtsov.NeuroNet
{
    class Neuron
    {
        // поля
        private NeuronType type; //тип нейрона 
        private double[] weights;//вес
        private double[] inputs;// входы
        private double output;//выход     (софт макс функция )
        private double derivative;//производная

        // конст для функ активации
        private double a = 0.01d;

        // свойства
        private double[] Weights { get => weights; set => weights = value; }
        private double[] Inputs { get => inputs; set => inputs = value; }
        public double Output { get => output; }
        public double Derivative { get => derivative; }

        // конструктор 
        public Neuron (double[] memoryWeights , NeuronType typeNeuron)
        {
            type = typeNeuron;
            weights = memoryWeights;
        }

        // метод активации нейрона( нелинейные преобразования ввходного сигнала)
        public void Activator(double[] i)
        {
            inputs = i;   // передача вектора входного сигнала в массив входных данных

            double sum = weights[0];   //афинное преобразование

            for( int j=0; j< inputs.Length; j++)
            {
                sum += inputs[j] * weights[j + 1];   // линейное преобразование
            }

            switch(type)
            {
                case NeuronType.Hidden:   // для нейрона скрытого слоя
                    output = Logistich(sum);
                    derivative = Logistich_Derivativator(sum);
                    break;

                case NeuronType.Output:   // для нейрона выходного слоя
                    output = Exp(sum);
                    break;
            }
        }

        // функция активации нейрона
        private double Logistich(double sum)
        {
            return 1.0 / (1.0 + Exp(-sum));
        }
        private double Logistich_Derivativator(double sum)
        {
            return Logistich(sum) * (1.0 - Logistich(sum));
        }




    }
}
