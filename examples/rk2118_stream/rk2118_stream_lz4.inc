static int extend_length(const uint8_t **in,const uint8_t *end,size_t *length)
{
    unsigned value;
    do {
        if(*in==end) return -1;
        value=*(*in)++;
        *length+=value;
    } while(value==255);
    return 0;
}

static int decompress_model(const uint8_t *in,size_t input_size)
{
    const uint8_t *end=in+input_size;
    size_t output=0;
    while(in<end) {
        unsigned token=*in++;
        size_t literals=token>>4;
        if(literals==15 && extend_length(&in,end,&literals)) return -1;
        if(literals>(size_t)(end-in)||literals>sizeof(model)-output) return -1;
        memcpy(model+output,in,literals);
        in+=literals;
        output+=literals;
        if(in==end) break;
        if(end-in<2) return -1;
        unsigned distance=in[0]|(unsigned)in[1]<<8;
        in+=2;
        if(!distance||distance>output) return -1;
        size_t count=token&15;
        if(count==15 && extend_length(&in,end,&count)) return -1;
        count+=4;
        if(count>sizeof(model)-output) return -1;
        for(size_t j=0;j<count;++j) model[output+j]=model[output+j-distance];
        output+=count;
    }
    return output==sizeof(model)?0:-1;
}
