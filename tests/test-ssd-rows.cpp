#include "llama-ssd-rows.h"
#include "ggml.h"
#include "ggml-quants.h"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <fcntl.h>
#include <stdexcept>
#include <unistd.h>
#include <vector>

int main() {
    ggml_init_params ip{1024*1024, nullptr, true};
    auto * ctx = ggml_init(ip);
    // Quantized values include all four codes, including +2, and multiple scale blocks.
    block_q2_0 blocks[2]{};
    for (int b=0;b<2;++b) {
        blocks[b].d=ggml_fp32_to_fp16(float(b+1));
        for (auto &q:blocks[b].qs) q=0xe4;
    }
    float qout[128];
    dequantize_row_q2_0(blocks,qout,128);
    for (int i=0;i<128;++i) assert(qout[i]==float((i%4)-1)*(i/64+1));

    char path[]="ssd-rows-test-XXXXXX";
    int fd=mkstemp(path);assert(fd>=0);
    constexpr int cols=160, rows=4000;
    constexpr size_t offset=17;
    std::vector<float> src(cols*rows);
    for (size_t i=0;i<src.size();++i) src[i]=float(i%12345)*0.25f;
    char prefix[offset]{};
    assert(write(fd,prefix,offset)==offset);
    assert(write(fd,src.data(),src.size()*sizeof(float))==(ssize_t)(src.size()*sizeof(float)));
    {
        llama_ssd_rows reader(fd,offset,GGML_TYPE_F32,cols,rows,32768);
        int32_t ids[]={0,25,26,rows-1,25,300,900,25};
        std::vector<float> out(cols*8);
        reader.read_rows(ids,8,out.data());
        for(int n=0;n<8;++n) for(int j=0;j<cols;++j) assert(out[n*cols+j]==src[ids[n]*cols+j]);
        assert(reader.cached_bytes()<=32768);
        auto read=reader.bytes_read();
        reader.read_rows(ids+7,1,out.data());
        assert(reader.bytes_read()==read);
        for(int32_t bad:{-1,rows}) {
            bool threw=false;try{reader.read_rows(&bad,1,out.data());}catch(const std::out_of_range&){threw=true;}
            assert(threw);
        }
    }
    // Exercise parallel gathers across batches, including duplicates and page seams.
    for (size_t budget : {32*16384, 512*16384}) {
        llama_ssd_rows reader(fd, offset, GGML_TYPE_F32, cols, rows, budget);
        std::vector<int32_t> ids{25, 25, rows-1};
        for (int i = 0; i < 600; ++i) ids.push_back((25 + 64*i) % rows);
        std::vector<float> out(cols*ids.size());
        reader.read_rows(ids.data(), ids.size(), out.data());
        for (size_t i = 0; i < ids.size(); ++i) {
            for (int j = 0; j < cols; ++j) assert(out[i*cols+j] == src[ids[i]*cols+j]);
        }
        assert(reader.cached_bytes() <= budget);
    }
    // Qwen4 and HY Flash BF16 tables are indexed by row, even at an unaligned file offset.
    for (int width : {128, 96}) {
        const size_t row_size = width*sizeof(ggml_bf16_t);
        std::vector<ggml_bf16_t> data(200*width);
        for (size_t i = 0; i < data.size(); ++i) data[i] = ggml_fp32_to_bf16(float(i%239));
        assert(pwrite(fd, data.data(), data.size()*sizeof(data[0]), offset) == (ssize_t)(200*row_size));
        llama_ssd_rows reader(fd, offset, GGML_TYPE_BF16, width, 200, 128*row_size);
        std::vector<int32_t> ids{199, 0, 64, 199};
        std::vector<float> out(ids.size()*width);
        reader.read_rows(ids.data(), ids.size(), out.data());
        reader.read_rows(ids.data(), ids.size(), out.data());
        assert(reader.bytes_read() == 3*row_size);
        for (size_t i = 0; i < out.size(); ++i) {
            assert(out[i] == float((ids[i/width]*width + i%width)%239));
        }
        ids.resize(200);
        for (int i = 0; i < 200; ++i) ids[i] = i;
        out.resize(ids.size()*width);
        reader.read_rows(ids.data(), ids.size(), out.data());
        assert(reader.cached_bytes() == 128*row_size);
        for (size_t i = 0; i < out.size(); ++i) assert(out[i] == float(i%239));
    }
    // Reject declared payload past EOF; an early EOF after opening must also be detected.
    bool threw=false;
    try{llama_ssd_rows bad(fd,offset,GGML_TYPE_F32,cols,rows+1,32768);}catch(const std::exception&){threw=true;}
    assert(threw);
    {
        llama_ssd_rows reader(fd,offset,GGML_TYPE_F32,cols,rows,32768);
        llama_ssd_rows batch(fd,offset,GGML_TYPE_F32,cols,rows,32*16384);
        assert(ftruncate(fd,offset+100)==0);
        int32_t id=rows-1;float out[cols];threw=false;
        try{reader.read_rows(&id,1,out);}catch(const std::exception&){threw=true;}
        assert(threw);
        int32_t ids[] = {25, rows-1};
        float pair[2*cols];
        for (int retry = 0; retry < 2; ++retry) {
            threw = false;
            try { batch.read_rows(ids, 2, pair); } catch (const std::runtime_error &) { threw = true; }
            assert(threw && batch.cached_bytes() == 0);
        }
    }
    // IQ4_NL is the actual PLE format: check nibble order, scales and page seams.
    {
        assert(ftruncate(fd, 0) == 0);
        assert(lseek(fd, 0, SEEK_SET) == 0);
        assert(write(fd, prefix, offset) == offset);
        std::vector<block_iq4_nl> blocks(rows * cols / 32);
        const int values[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
        for (size_t b=0;b<blocks.size();++b) {
            blocks[b].d=ggml_fp32_to_fp16(float(b%4+1));
            for (int j=0;j<16;++j) blocks[b].qs[j]=(j&15)|(((j+3)&15)<<4);
        }
        const size_t bytes=blocks.size()*sizeof(block_iq4_nl);
        assert(write(fd,blocks.data(),bytes)==(ssize_t)bytes);
        llama_ssd_rows reader(fd,offset,GGML_TYPE_IQ4_NL,cols,rows,32768);
        int32_t ids[]={181,182,364,3999,0,182};
        std::vector<float> out(6*cols);
        reader.read_rows(ids,6,out.data());
        for(int i=0;i<6;++i) for(int j=0;j<cols;++j) {
            int b=ids[i]*(cols/32)+j/32, q=j%32;
            float expected=float(b%4+1)*values[q<16?q:(q-16+3)%16];
            assert(out[i*cols+j]==expected);
        }
        assert(reader.cached_bytes()<=32768);
    }
    close(fd);unlink(path);ggml_free(ctx);
    puts("SSD row bounds, page crossings, eviction, repeated reads, truncated files and Q2_0 values: PASS");
}
