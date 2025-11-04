using System;
using System.IO;

namespace PI_32_2_konevtsov.NeuroNet
{
    class InputLayer
    {
        public double[,] trainset; //100 изображений в обучающей выборке 
        public double[,] testset; // 10 изображений в тестовой выборке

        // свойства
        public double[,] Trainset { get => trainset; }
        public double[,] Testset { get =>  testset; }

        // конструктор
        public InputLayer(NetworkMode nm)
        {
            string path = AppDomain.CurrentDomain.BaseDirectory; //дирректория где находится exe 
            string[] tmpArrStr;
            string [] tmpStr;   

            switch (nm)
            {
                case NetworkMode.Train:
                    tmpArrStr = File.ReadAllLines(path + "train.txt"); //счиатывание из файла обучающей выборки
                    trainset = new double[tmpArrStr.Length,16]; //определение массива обучающей выборки

                    for (int i = 0; i < tmpArrStr.Length; i++)          //цикл перебора строк обучающей выборки
                    {
                        tmpStr = tmpArrStr[i].Split(' ');  // разбиение  i-ой строки на массив отдельных символов
                        for (int j = 0; j<16; j++)   //цикл заполнение i-ой строки обучающей выборки
                        {
                            trainset[i, j] = double.Parse(tmpStr[j]); // строковое значение числа преобразуемой в само число двойной точности
                        }
                    }
                    Shuffling_Array_Rows(trainset); // перетасовка обучающей выборки методом Фишера-Йетса
                    break;


                case NetworkMode.Test:
                    tmpArrStr = File.ReadAllLines(path + "test.txt"); //счиатывание из файла тестовой выборки
                    testset = new double[tmpArrStr.Length, 16]; //определение массива тестовой выборки

                    for (int i = 0; i < tmpArrStr.Length; i++)          //цикл перебора строк тестовой выборки
                    {
                        tmpStr = tmpArrStr[i].Split(' ');  // разбиение  i-ой строки на массив отдельных символов
                        for (int j = 0; j < 16; j++)   //цикл заполнение i-ой строки тестовой выборки
                        {
                            testset[i, j] = double.Parse(tmpStr[j]); // строковое значение числа преобразуемой в само число двойной точности
                        }
                    }
                    Shuffling_Array_Rows(testset); // перетасовка тестовой выборки методом Фишера-Йетса
                    break;
            }


        }
        // перетасовка строк массива методом Фишера-Йетса. Fisher-Yates method.
        public void Shuffling_Array_Rows(double[,] arr)
        {
            Random rnd = new Random();
            int rows = arr.GetLength(0);
            int cols = arr.GetLength(1);

            for (int i = rows - 1; i > 0; i--)
            {
                int j = rnd.Next(i + 1); // случайный индекс от 0 до i
                                         // обмен строк i и j
                for (int k = 0; k < cols; k++)
                {
                    double tmp = arr[i, k];
                    arr[i, k] = arr[j, k];
                    arr[j, k] = tmp;
                }
            }
        }


    }
}
