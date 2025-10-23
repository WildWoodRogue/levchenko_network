using System;
using System.Windows.Forms;
using System.IO;
using System.Linq;


namespace PI_32_2_konevtsov.NeuroNet
{
    abstract class Layer
    {
        // поля
        protected string name_Layer;
        string pathDirWeights; // путь к каталогу , где находятся файлы синапт. весов
        string pathFileWeights; // путь к файлу синапт. весов для нейросети
        protected int numofneurons; // число нейронов текущего слоя
        protected int numofprevneurons; // число нейронов предыдущего слоя
        protected const double learningrate = 0.060; //  скорость обучения
        protected const double momentum = 0.050d; // момент инерции
        protected double[,] lastdeltaweights; // веса предыдущей итерации обучения
        protected Neuron[] neurons; // массив нейронов текущего слоя


        // Свойства
        public Neuron[] Neurons { get => neurons; set => neurons = value; } // массив нейронов слоя
        public double[] Data // передача входных данных на нейроны слоя и активация нейрона
        {
            set
            {
                for (int i = 0; i < numofneurons; i++)
                {
                    Neurons[i].Activator(value);
                }
            }
        }

        // Конструктор 
        protected Layer(int non, int nopn, NeuronType nt, string nm_Layer)
        {
            numofneurons = non;
            numofprevneurons = nopn;
            Neurons = new Neuron[non];
            name_Layer = nm_Layer;
            pathDirWeights = AppDomain.CurrentDomain.BaseDirectory + "memory\\";
            pathFileWeights = pathDirWeights + name_Layer + "_memory.csv";

            lastdeltaweights = new double[non, nopn + 1];
            double[,] Weights;

            if (File.Exists(pathFileWeights))
                Weights = WeightInitialize(MemoryMode.GET, pathFileWeights);
            else
            {
                Directory.CreateDirectory(pathDirWeights);
                Weights = WeightInitialize(MemoryMode.INIT, pathFileWeights);
            }

            for (int i = 0; i < non; i++)
            {
                double[] tmp_weights = new double[nopn + 1];
                for (int j = 0; j < nopn + 1; j++)
                {
                    tmp_weights[j] = Weights[i, j];
                }
                Neurons[i] = new Neuron(tmp_weights, nt);
            }
        }

        // Метод работы с масивом синапт. весов слоя
        public double[,] WeightInitialize(MemoryMode mm, string path)
        {
            char[] delim = new char[] { ';', ' ' };
            string tmpStr;
            string[] tmpStrWeights;
            double[,] weights = new double[numofneurons, numofprevneurons + 1];

            switch (mm)
            {
                case MemoryMode.GET:
                    tmpStrWeights = File.ReadAllLines(path);

                    string[] memory_element;
                    for (int i = 0; i < numofneurons; i++)
                    {
                        memory_element = tmpStrWeights[i].Split(delim);
                        for (int j = 0; j < numofprevneurons + 1; j++)
                        {
                            weights[i, j] = double.Parse(memory_element[j].Replace(',', '.'),
                                System.Globalization.CultureInfo.InvariantCulture);
                        }
                    }
                    break;

                case MemoryMode.SET:
                    // Создание StreamWriter для записи в файл (false означает перезапись файла)
                    using (StreamWriter sw = new StreamWriter(path, false))
                    {
                        for (int i = 0; i < numofneurons; i++)
                        {
                            for (int j = 0; j < numofprevneurons + 1; j++)
                            {
                                // Запись значения веса в файл с заменой запятых на точки
                                sw.Write(weights[i, j].ToString().Replace(',', '.'));

                                // Добавление разделителя после каждого элемента, кроме последнего
                                if (j != numofprevneurons) sw.Write(";");
                            }
                            sw.WriteLine();
                        }
                    }

                    break;

                case MemoryMode.INIT:
                    Random random = new Random();
                    double tmpRatio;
                    double tmpShift;
                    double[] tmpArr = new double[numofprevneurons + 1];
                    tmpStrWeights = new string[numofneurons];

                    for (int i = 0; i < numofneurons; i++)
                    {
                        for (int j = 0; j < numofprevneurons + 1; j++)
                        {
                            tmpArr[j] = random.NextDouble();
                        }
                        tmpShift = tmpArr.Average();

                        double[] tmpArr2 = new double[numofprevneurons + 1];
                        for (int j = 0; j < numofprevneurons + 1; j++)
                        {
                            tmpArr2[j] = tmpArr[j] * tmpArr[j];
                        }

                        tmpRatio = tmpArr2.Average() - Math.Pow(tmpShift, 2);
                        for (int j = 0; j < numofprevneurons + 1; j++)
                        {
                            tmpArr[j] = (tmpArr[j] - tmpShift) / tmpRatio;
                            weights[i, j] = tmpArr[j];
                        }
                    }

                    tmpStr = "";
                    for (int i = 0; i < numofneurons; i++)
                    {
                        for (int j = 0; j < numofprevneurons + 1; j++)
                        {
                            tmpStr += weights[i, j].ToString() + " ";
                        }
                        tmpStr += "\n";
                    }
                    Console.WriteLine(tmpStr);
                    File.AppendAllText(path, tmpStr);
                    break;

                default:
                    break;
            }
            return weights;
        }

        abstract public void Recognize(Network net, Layer nextlayer);
        abstract public double[] BackwardPass(double[] stuff);

    }
}
