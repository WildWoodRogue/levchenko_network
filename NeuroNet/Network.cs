
using System.Runtime.InteropServices;

namespace PI_32_2_konevtsov.NeuroNet
{
    class Network
    {
        private InputLayer input_layer = null;
        private HiddenLayer hidden_layer1 = new HiddenLayer(70,15, NeuronType.Hidden, nameof(hidden_layer1));
        private HiddenLayer hidden_layer2 = new HiddenLayer(31, 70, NeuronType.Hidden, nameof(hidden_layer2));
        private OutputLayer output_layer = new OutputLayer(10, 31, NeuronType.Output, nameof(output_layer));

        private double[] fact = new double[10];
        private double[] e_error_avr; 
        // свойства 
        public double[] Fact { get => fact; }  // массив фактического выхода сети 
         // сред значение энергии ошибки эпохи обучения
        public double [] E_eroor_avr { get => e_error_avr; set => e_error_avr = value; }

        // конструктор
        public Network() { }


        public void ForwardPass(Network net, double[] netInput)
        {
            net.hidden_layer1.Data = netInput;
            net.hidden_layer1.Recognize(null, net.hidden_layer2);
            net.hidden_layer1.Recognize(null, net.hidden_layer2);
            net.output_layer.Recognize(net, null);
        }


        public void Train(Network net)    //backpropagation method
        {
            net.input_layer = new InputLayer(NetworkMode.Train); // инициализация входного слоя для формирования множества обучающих образов
            int epoches = 10;    //количество эпох обучения
            double tmpSumError;     //временная переменная суммы ошибок
            double[] errors;        // вектор(массив) сигнала ошибки выходного слоя
            double[] temp_gsums1;   // вектор градиента 1-го сскрытого слоя
            double[] temp_gsums2;   // вектор градиента 2-го сскрытого слоя

            e_error_avr = new double[epoches];

            for (int k = 0; k < epoches; k++) // перебор эпох обучения
            {
                e_error_avr[k] = 0; // вначале каждой эпохи обучения значение средней энергии ошибки эпохи обнуляется 
                net.input_layer.Shuffling_Array_Rows(net.input_layer.Trainset); // перетасовка обучающей выборки методом Фишера-Йетас 

                for (int i = 0; i<net.input_layer.Trainset.GetLength(0); i++)
                {
                    double[] tmpTrain = new double[15];
                    for (int j = 0; j<tmpTrain.Length; j++)
                        tmpTrain[i] = net.input_layer.Trainset[i,j+1];


                    //прямой проход
                    ForwardPass(net, tmpTrain); //прямой проход обучабщего образа

                    // вычисление ошибки по итерации
                    tmpSumError = 0; // для каждого обучающего образа среднее значение ошибки этого образа обнуляется
                    errors = new double[net.fact.Length]; // переопределение массива сигнала ошибки выходного слоя
                    for (int x = 0; x<errors.Length; x++)
                    {
                        if (x == net.input_layer.Trainset[i, 0]) // если номер выходного слоя нейрона свопрадает с желаемым откликом
                            errors[x] = 1.0 - net.fact[x];
                        else
                            errors[x] = 0.0 - net.fact[x]; 

                        tmpSumError += errors[x]*errors[x]/2;
                    
                    }
                    e_error_avr[k] += tmpSumError/errors.Length; //суммарное значение ошибки k-ой эпохи 

                    // обратный проход и коррекция весов!!!!!! (типо важно
                    temp_gsums2 = net.output_layer.BackwardPass(errors);
                    temp_gsums1 = net.hidden_layer2.BackwardPass(temp_gsums2);
                    net.hidden_layer1.BackwardPass(temp_gsums1);

                }
                e_error_avr[k] /= net.input_layer.Trainset.GetLength(0);  // среднее значение энергии ошибки одной эпохи
            }
            net.input_layer = null; // обнуление (уборка) входного слоя

            // запись скорректированных весов в "пямять"
            net.hidden_layer1.WeightInitialize(MemoryMode.SET, nameof(hidden_layer1) + "_memory.csv");
            net.hidden_layer2.WeightInitialize(MemoryMode.SET, nameof(hidden_layer2) + "_memory.csv");
            net.output_layer.WeightInitialize(MemoryMode.SET, nameof(output_layer) + "_memory.csv");



        }


    }
}
