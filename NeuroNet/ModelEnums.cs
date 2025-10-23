
namespace PI_32_2_konevtsov.NeuroNet
{
    enum MemoryMode  // режимы работы памяти
    {
        GET,
        SET,
        INIT,

    }
    enum NeuronType // тип нейрона 
    {
        Hidden,
        Output,
    }
    enum NetworkMode // режимы работы сети
    {
        Train,
        Test,
        Demo,
    }
}
