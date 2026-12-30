// SPDX-License-Identifier: Apache-2.0
#include <ATen/ATen.h>
#include <torch/library.h>
#include "hpu_ops/op_backend.h"
namespace {
constexpr const char* names[]={"custom_op::custom_deepseek_v41_index_scores_gaudi2",
    "custom_op::custom_deepseek_v41_index_threshold_gaudi2", "custom_op::custom_deepseek_v41_index_emit_gaudi2",
    "custom_op::custom_deepseek_v41_index_scores_decoded_gaudi2"};
using Meta=habana::PartialOutputMetaDataVector;
struct Params {int ratio,reindex,blocks,local_heads;};
struct ThresholdParams {int ratio,reindex,blocks,variant;};
constexpr auto reduce_schema = "custom_op::custom_deepseek_v41_index_reduce_bf16_gaudi2";
struct ReduceParams {int ratio,local_heads;};
constexpr auto decode_topk_threshold_schema =
    "custom_op::custom_deepseek_v41_decode_topk_threshold_gaudi2";
constexpr auto decode_topk_emit_schema =
    "custom_op::custom_deepseek_v41_decode_topk_emit_gaudi2";
constexpr auto decode_topk_threshold2_schema =
    "custom_op::custom_deepseek_v41_decode_topk_threshold2_gaudi2";
constexpr auto decode_topk_emit2_schema =
    "custom_op::custom_deepseek_v41_decode_topk_emit2_gaudi2";
constexpr auto decode_index_gather_f32_schema =
    "custom_op::custom_deepseek_v41_decode_index_gather_f32_gaudi2";
constexpr auto decode_index_gather_bf16_schema =
    "custom_op::custom_deepseek_v41_decode_index_gather_bf16_gaudi2";
constexpr auto decode_index_reduce_f32_schema =
    "custom_op::custom_deepseek_v41_decode_index_reduce_f32_gaudi2";
constexpr auto decode_index_reduce_bf16_schema =
    "custom_op::custom_deepseek_v41_decode_index_reduce_bf16_gaudi2";
struct DecodeTopkThresholdParams {int width,topk;};
struct DecodeTopkThreshold2Params {int width,topk,spb,workers;};
struct DecodeTopkEmitParams {int meta_width,topk,spb;};
struct DecodeTopkEmit2Params {int meta_width,topk,spb,workers;};
struct DecodeIndexParams {int width,spb;};
int emit_workers(int64_t batch) {
    (void)batch;
    return 24;
}
Meta reduce_metadata(const at::Stack& s) {
    const auto raw=s.at(0).toTensor(),weights=s.at(1).toTensor(),positions=s.at(2).toTensor();
    const int64_t ratio=s.at(3).toInt(),local_heads=s.at(4).toInt(),batch=raw.size(0),rows=raw.size(2);
    TORCH_CHECK((ratio==1||ratio==2)&&raw.scalar_type()==at::kBFloat16&&raw.dim()==3&&
        batch>=1&&batch<=64&&raw.size(1)==32&&local_heads>0&&32%local_heads==0&&rows>=512&&rows<=16384&&rows%64==0&&
        weights.scalar_type()==at::kBFloat16&&weights.sizes()==at::IntArrayRef({batch,32})&&
        positions.scalar_type()==at::kInt&&positions.sizes()==at::IntArrayRef({batch}),
        "Invalid index MME reduction contract");
    for(unsigned i=0;i<3;++i){const auto t=s.at(i).toTensor();
        TORCH_CHECK(t.is_contiguous()&&!t.requires_grad()&&t.device()==raw.device(),
                    "Index MME reduction tensors must be contiguous on one device");}
    return {{at::kFloat,{batch,rows}}};
}
Meta decode_topk_threshold_metadata(const at::Stack& s) {
    const auto scores=s.at(0).toTensor();
    const int64_t topk=s.at(1).toInt();
    TORCH_CHECK(scores.scalar_type()==at::kFloat&&scores.dim()==2&&scores.size(0)>=1&&
        scores.size(0)<=64&&scores.size(1)>=128&&scores.size(1)<=8192&&scores.size(1)%128==0&&
        topk>=1&&topk<=512&&topk<=scores.size(1)&&scores.is_contiguous()&&!scores.requires_grad(),
        "Invalid decode index TopK threshold contract");
    return {{at::kInt,{scores.size(0),1+2*(scores.size(1)/32)}}};
}
Meta decode_topk_emit_metadata(const at::Stack& s) {
    const auto meta=s.at(0).toTensor(),blocks=s.at(1).toTensor();
    const auto requests=s.at(2).toTensor(),visible=s.at(3).toTensor();
    const int64_t topk=s.at(4).toInt(),spb=s.at(5).toInt();
    const int64_t meta_width=meta.size(1);
    TORCH_CHECK(meta.scalar_type()==at::kInt&&meta.dim()==2&&meta.size(0)>=1&&
        meta.size(0)<=64&&meta_width>=9&&(meta_width-1)%2==0&&(meta_width-1)/2<=256&&
        blocks.scalar_type()==at::kInt&&blocks.dim()==2&&blocks.size(0)>=1&&blocks.size(1)>=1&&
        requests.scalar_type()==at::kInt&&requests.dim()==1&&requests.numel()==meta.size(0)&&
        visible.scalar_type()==at::kInt&&visible.dim()==1&&visible.numel()==meta.size(0)&&
        (spb==64||spb==128)&&topk>=1&&topk<=512,
        "Invalid decode index TopK emit contract");
    for(unsigned i=0;i<4;++i){const auto t=s.at(i).toTensor();
        TORCH_CHECK(t.is_contiguous()&&!t.requires_grad()&&t.device()==meta.device(),
                    "Decode index TopK tensors must be contiguous on one device");}
    return {{at::kInt,{meta.size(0),topk}}};
}
Meta decode_topk_threshold2_metadata(const at::Stack& s) {
    const auto scores=s.at(0).toTensor();
    const auto blocks=s.at(1).toTensor(),requests=s.at(2).toTensor();
    const auto visible=s.at(3).toTensor();
    const int64_t topk=s.at(4).toInt(),spb=s.at(5).toInt();
    TORCH_CHECK(scores.scalar_type()==at::kFloat&&scores.dim()==2&&scores.size(0)>=1&&
        scores.size(0)<=64&&scores.size(1)>=128&&scores.size(1)<=9216&&scores.size(1)%128==0&&
        topk>=1&&topk<=512&&topk<=scores.size(1)&&
        blocks.scalar_type()==at::kInt&&blocks.dim()==2&&blocks.size(0)>=1&&blocks.size(1)>=1&&
        requests.scalar_type()==at::kInt&&requests.dim()==1&&requests.numel()==scores.size(0)&&
        visible.scalar_type()==at::kInt&&visible.dim()==1&&visible.numel()==scores.size(0)&&
        (spb==64||spb==128)&&scores.size(1)%spb==0,
        "Invalid decode index TopK threshold2 contract");
    for(unsigned i=0;i<4;++i){const auto t=s.at(i).toTensor();
        TORCH_CHECK(t.is_contiguous()&&!t.requires_grad()&&t.device()==scores.device(),
                    "Decode index TopK threshold2 tensors must be contiguous on one device");}
    const int64_t workers=emit_workers(scores.size(0));
    return {{at::kInt,{scores.size(0),1+2*(scores.size(1)/32)+2*workers}}};
}
Meta decode_topk_emit2_metadata(const at::Stack& s) {
    const auto meta=s.at(0).toTensor(),blocks=s.at(1).toTensor();
    const auto requests=s.at(2).toTensor(),visible=s.at(3).toTensor();
    const int64_t topk=s.at(4).toInt(),spb=s.at(5).toInt();
    const int64_t meta_width=meta.size(1);
    const int64_t workers=emit_workers(meta.size(0));
    TORCH_CHECK(meta.scalar_type()==at::kInt&&meta.dim()==2&&meta.size(0)>=1&&
        meta.size(0)<=64&&meta_width>=1+8+2*workers&&
        (meta_width-1-2*workers)%2==0&&(meta_width-1-2*workers)/2<=288&&
        blocks.scalar_type()==at::kInt&&blocks.dim()==2&&blocks.size(0)>=1&&blocks.size(1)>=1&&
        requests.scalar_type()==at::kInt&&requests.dim()==1&&requests.numel()==meta.size(0)&&
        visible.scalar_type()==at::kInt&&visible.dim()==1&&visible.numel()==meta.size(0)&&
        (spb==64||spb==128)&&topk>=1&&topk<=512,
        "Invalid decode index TopK emit2 contract");
    for(unsigned i=0;i<4;++i){const auto t=s.at(i).toTensor();
        TORCH_CHECK(t.is_contiguous()&&!t.requires_grad()&&t.device()==meta.device(),
                    "Decode index TopK emit2 tensors must be contiguous on one device");}
    return {{at::kInt,{meta.size(0),topk}}};
}
Meta decode_index_gather_metadata(const at::Stack& s,at::ScalarType out_type,
                                  int64_t out_width,bool cache_pairs=false) {
    const auto cache=s.at(0).toTensor(),blocks=s.at(1).toTensor();
    const auto requests=s.at(2).toTensor();
    const int64_t width=s.at(3).toInt(),spb=s.at(4).toInt();
    TORCH_CHECK(cache.scalar_type()==(cache_pairs?at::kInt:at::kBFloat16)&&cache.dim()==2&&
        cache.size(0)>=1&&cache.size(1)==(cache_pairs?64:128)&&
        blocks.scalar_type()==at::kInt&&blocks.dim()==2&&blocks.size(0)>=1&&blocks.size(1)>=1&&
        requests.scalar_type()==at::kInt&&requests.dim()==1&&requests.size(0)>=1&&
        requests.size(0)<=64&&width>=128&&width<=9216&&width%128==0&&
        (spb==64||spb==128)&&width%spb==0,
        "Invalid decode index gather contract");
    for(unsigned i=0;i<3;++i){const auto t=s.at(i).toTensor();
        TORCH_CHECK(t.is_contiguous()&&!t.requires_grad()&&t.device()==cache.device(),
                    "Decode index gather tensors must be contiguous on one device");}
    return {{out_type,{requests.size(0),width,out_width}}};
}
Meta decode_index_reduce_metadata(const at::Stack& s,at::ScalarType in_type) {
    const auto part=s.at(0).toTensor(),weights=s.at(1).toTensor();
    const auto blocks=s.at(2).toTensor(),requests=s.at(3).toTensor();
    const auto visible=s.at(4).toTensor();
    const int64_t width=s.at(5).toInt(),spb=s.at(6).toInt();
    const int64_t batch=part.size(0);
    TORCH_CHECK(part.scalar_type()==in_type&&part.dim()==3&&batch>=1&&batch<=64&&
        part.size(1)==32&&part.size(2)==width&&width>=128&&width<=9216&&width%128==0&&
        (spb==64||spb==128)&&width%spb==0&&
        weights.scalar_type()==at::kFloat&&weights.sizes()==at::IntArrayRef({batch,32})&&
        blocks.scalar_type()==at::kInt&&blocks.dim()==2&&blocks.size(0)>=1&&blocks.size(1)>=1&&
        requests.scalar_type()==at::kInt&&requests.sizes()==at::IntArrayRef({batch})&&
        visible.scalar_type()==at::kInt&&visible.sizes()==at::IntArrayRef({batch}),
        "Invalid decode index reduce contract");
    for(unsigned i=0;i<5;++i){const auto t=s.at(i).toTensor();
        TORCH_CHECK(t.is_contiguous()&&!t.requires_grad()&&t.device()==part.device(),
                    "Decode index reduce tensors must be contiguous on one device");}
    return {{at::kFloat,{batch,width}}};
}
Meta metadata(unsigned mode,const at::Stack& s) {
    const bool score_mode=mode==0||mode==3;
    const unsigned tensors=score_mode?6:mode==1?2:4;
    const int ratio=s.at(tensors).toInt(),reindex=s.at(tensors+1).toInt();
    TORCH_CHECK((ratio==1||ratio==2) && (reindex==0||reindex==1),"Invalid indexer ratio/mode");
    const auto first=s.at(0).toTensor();
    for(unsigned i=0;i<tensors;++i) {
        const auto t=s.at(i).toTensor();
        TORCH_CHECK(t.is_contiguous()&&!t.requires_grad()&&t.device()==first.device(),"Indexer tensors must be contiguous on one device");
    }
    if(score_mode) {
        const auto w=s.at(1).toTensor(),cache=s.at(2).toTensor(),pages=s.at(3).toTensor();
        const auto position=s.at(4).toTensor(),candidates=s.at(5).toTensor();
        const int64_t capacity=s.at(8).toInt();
        const int64_t local_heads=s.at(9).toInt();
        TORCH_CHECK(local_heads>0&&32%local_heads==0,"Invalid per-shard index head count");
        const int64_t batch=position.numel();
        const bool batched=pages.dim()==2;
        TORCH_CHECK(batch>=1&&batch<=64&&(!batched?batch==1:pages.size(0)==batch),"Invalid indexer request batch");
        TORCH_CHECK(first.scalar_type()==at::kBFloat16&&first.sizes()==at::IntArrayRef({batch,32,128}) &&
            w.scalar_type()==at::kBFloat16&&w.sizes()==at::IntArrayRef({batch,32}) &&
            cache.scalar_type()==(mode==0?at::kByte:at::kBFloat16)&&cache.dim()==2&&
            cache.size(1)==(mode==0?68:128) &&
            pages.scalar_type()==at::kInt&&(pages.dim()==1||batched)&&pages.size(-1)>0 &&
            position.scalar_type()==at::kInt&&position.sizes()==at::IntArrayRef({batch}) &&
            candidates.scalar_type()==at::kInt&&candidates.sizes()==at::IntArrayRef({batch,2048}) &&
            capacity>=512&&capacity<=1048576&&capacity%64==0 &&
            (reindex?capacity==16384:capacity<=pages.size(-1)*(128/ratio)),"Invalid paged index scoring contract");
        if(batched)return {{at::kFloat,{batch,capacity}},{at::kFloat,{batch,((capacity/8+63)/64)*64}}};
        return {{at::kFloat,{capacity}},{at::kFloat,{((capacity/8+63)/64)*64}}};
    }
    const auto position=s.at(1).toTensor();
    const int blocks=s.at(tensors+2).toInt();
    const bool batched=first.dim()==2;
    const int64_t batch=position.numel();
    TORCH_CHECK(batch>=1&&batch<=64&&(!batched?batch==1:first.size(0)==batch)&&
        first.scalar_type()==at::kFloat&&(first.dim()==1||batched)&&first.size(-1)%64==0 &&
        position.scalar_type()==at::kInt&&position.sizes()==at::IntArrayRef({batch})&&
        (blocks==0||blocks==1),"Invalid index selection score/length contract");
    if(mode==1)TORCH_CHECK(s.at(5).toInt()>=0&&s.at(5).toInt()<=1,"Invalid exact threshold variant");
    const int64_t stats_width=50+((first.size(-1)+127)/128)*8;
    if(mode==1)return {{at::kInt,batched?std::vector<int64_t>{batch,stats_width}:std::vector<int64_t>{stats_width}}};
    const auto candidates=s.at(2).toTensor();
    TORCH_CHECK(candidates.scalar_type()==at::kInt&&candidates.sizes()==at::IntArrayRef({batch,2048}),
                "Invalid index selection candidates");
    if(mode==2) {
        const auto stats=s.at(3).toTensor();
        TORCH_CHECK(stats.scalar_type()==at::kInt&&
            stats.sizes()==(batched?std::vector<int64_t>{batch,stats_width}:std::vector<int64_t>{stats_width}),
            "Invalid index selection metadata");
    }
    return {{at::kInt,{batch,blocks?2048:512}}};
}
const bool registered=[] {
    for(unsigned mode=0;mode<4;++mode)habana::custom_op::registerUserCustomOp(names[mode],names[mode]+11,
        [mode](const at::Stack& s){return metadata(mode,s);},
        [mode](const at::Stack& s,size_t& bytes)->std::shared_ptr<void> {
            const bool score_mode=mode==0||mode==3;
            const unsigned base=score_mode?6:mode==1?2:4;
            if(mode==1){
                bytes=sizeof(ThresholdParams);
                return std::make_shared<ThresholdParams>(ThresholdParams{int(s.at(2).toInt()),int(s.at(3).toInt()),int(s.at(4).toInt()),int(s.at(5).toInt())});
            }
            bytes=score_mode?sizeof(Params):3*sizeof(int);
            return std::make_shared<Params>(Params{int(s.at(base).toInt()),int(s.at(base+1).toInt()),
                score_mode?0:int(s.at(base+2).toInt()),score_mode?int(s.at(9).toInt()):16});
        });
    habana::custom_op::registerUserCustomOp(reduce_schema,reduce_schema+11,reduce_metadata,
        [](const at::Stack& s,size_t& bytes)->std::shared_ptr<void> {
            bytes=sizeof(ReduceParams);return std::make_shared<ReduceParams>(ReduceParams{int(s.at(3).toInt()),int(s.at(4).toInt())});
        });
    habana::custom_op::registerUserCustomOp(decode_topk_threshold_schema,
        decode_topk_threshold_schema+11,decode_topk_threshold_metadata,
        [](const at::Stack& s,size_t& bytes)->std::shared_ptr<void> {
            bytes=sizeof(DecodeTopkThresholdParams);
            return std::make_shared<DecodeTopkThresholdParams>(DecodeTopkThresholdParams{
                int(s.at(0).toTensor().size(1)),int(s.at(1).toInt())});
        });
    habana::custom_op::registerUserCustomOp(decode_topk_emit_schema,
        decode_topk_emit_schema+11,decode_topk_emit_metadata,
        [](const at::Stack& s,size_t& bytes)->std::shared_ptr<void> {
            bytes=sizeof(DecodeTopkEmitParams);
            return std::make_shared<DecodeTopkEmitParams>(DecodeTopkEmitParams{
                int(s.at(0).toTensor().size(1)),int(s.at(4).toInt()),int(s.at(5).toInt())});
        });
    habana::custom_op::registerUserCustomOp(decode_topk_threshold2_schema,
        decode_topk_threshold2_schema+11,decode_topk_threshold2_metadata,
        [](const at::Stack& s,size_t& bytes)->std::shared_ptr<void> {
            bytes=sizeof(DecodeTopkThreshold2Params);
            return std::make_shared<DecodeTopkThreshold2Params>(DecodeTopkThreshold2Params{
                int(s.at(0).toTensor().size(1)),int(s.at(4).toInt()),int(s.at(5).toInt()),
                emit_workers(s.at(0).toTensor().size(0))});
        });
    habana::custom_op::registerUserCustomOp(decode_topk_emit2_schema,
        decode_topk_emit2_schema+11,decode_topk_emit2_metadata,
        [](const at::Stack& s,size_t& bytes)->std::shared_ptr<void> {
            bytes=sizeof(DecodeTopkEmit2Params);
            return std::make_shared<DecodeTopkEmit2Params>(DecodeTopkEmit2Params{
                int(s.at(0).toTensor().size(1)),int(s.at(4).toInt()),int(s.at(5).toInt()),
                emit_workers(s.at(0).toTensor().size(0))});
        });
    habana::custom_op::registerUserCustomOp(decode_index_gather_f32_schema,
        decode_index_gather_f32_schema+11,
        [](const at::Stack& s){return decode_index_gather_metadata(s,at::kFloat,128);},
        [](const at::Stack& s,size_t& bytes)->std::shared_ptr<void> {
            bytes=sizeof(DecodeIndexParams);
            return std::make_shared<DecodeIndexParams>(DecodeIndexParams{
                int(s.at(3).toInt()),int(s.at(4).toInt())});
        });
    habana::custom_op::registerUserCustomOp(decode_index_gather_bf16_schema,
        decode_index_gather_bf16_schema+11,
        [](const at::Stack& s){return decode_index_gather_metadata(s,at::kInt,64,true);},
        [](const at::Stack& s,size_t& bytes)->std::shared_ptr<void> {
            bytes=sizeof(DecodeIndexParams);
            return std::make_shared<DecodeIndexParams>(DecodeIndexParams{
                int(s.at(3).toInt()),int(s.at(4).toInt())});
        });
    habana::custom_op::registerUserCustomOp(decode_index_reduce_f32_schema,
        decode_index_reduce_f32_schema+11,
        [](const at::Stack& s){return decode_index_reduce_metadata(s,at::kFloat);},
        [](const at::Stack& s,size_t& bytes)->std::shared_ptr<void> {
            bytes=sizeof(DecodeIndexParams);
            return std::make_shared<DecodeIndexParams>(DecodeIndexParams{
                int(s.at(5).toInt()),int(s.at(6).toInt())});
        });
    habana::custom_op::registerUserCustomOp(decode_index_reduce_bf16_schema,
        decode_index_reduce_bf16_schema+11,
        [](const at::Stack& s){return decode_index_reduce_metadata(s,at::kBFloat16);},
        [](const at::Stack& s,size_t& bytes)->std::shared_ptr<void> {
            bytes=sizeof(DecodeIndexParams);
            return std::make_shared<DecodeIndexParams>(DecodeIndexParams{
                int(s.at(5).toInt()),int(s.at(6).toInt())});
        });
    return true;
}();
template<bool Fake,unsigned Mode> std::vector<at::Tensor> execute(const at::Stack& s) {
    const auto meta=metadata(Mode,s);const auto x=s.at(0).toTensor();
    if(Fake) {std::vector<at::Tensor> outputs;
        for(const auto& m:meta)outputs.push_back(at::empty(m.shape,x.options().dtype(m.dtype)));return outputs;}
    TORCH_CHECK(registered&&x.device().type()==at::kHPU);
    auto descriptor=habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor(names[Mode]);
    return descriptor.execute(s);
}
template<bool Fake> std::tuple<at::Tensor,at::Tensor> score(const at::Tensor& q,const at::Tensor& w,const at::Tensor& cache,
    const at::Tensor& pages,const at::Tensor& pos,const at::Tensor& candidates,int64_t ratio,int64_t reindex,int64_t capacity,int64_t local_heads) {
    auto out=execute<Fake,0>({q,w,cache,pages,pos,candidates,ratio,reindex,capacity,local_heads});return {out[0],out[1]};
}
template<bool Fake> std::tuple<at::Tensor,at::Tensor> score_decoded(const at::Tensor& q,const at::Tensor& w,const at::Tensor& cache,
    const at::Tensor& pages,const at::Tensor& pos,const at::Tensor& candidates,int64_t ratio,int64_t reindex,int64_t capacity,int64_t local_heads) {
    auto out=execute<Fake,3>({q,w,cache,pages,pos,candidates,ratio,reindex,capacity,local_heads});return {out[0],out[1]};
}
template<bool Fake> at::Tensor threshold(const at::Tensor& scores,const at::Tensor& pos,int64_t ratio,int64_t reindex,int64_t blocks,int64_t variant) {
    return execute<Fake,1>({scores,pos,ratio,reindex,blocks,variant})[0];
}
template<bool Fake> at::Tensor emit(const at::Tensor& scores,const at::Tensor& pos,const at::Tensor& candidates,
    const at::Tensor& stats,int64_t ratio,int64_t reindex,int64_t blocks) {
    return execute<Fake,2>({scores,pos,candidates,stats,ratio,reindex,blocks})[0];
}
template<bool Fake> at::Tensor reduce(const at::Tensor& raw,const at::Tensor& weights,
                                      const at::Tensor& positions,int64_t ratio,int64_t local_heads) {
    const auto meta=reduce_metadata({raw,weights,positions,ratio,local_heads});
    if(Fake)return at::empty(meta[0].shape,raw.options().dtype(at::kFloat));
    TORCH_CHECK(registered&&raw.device().type()==at::kHPU);
    auto descriptor=habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor(reduce_schema);
    return descriptor.execute({raw,weights,positions,ratio,local_heads}).at(0);
}
template<bool Fake> at::Tensor decode_topk_threshold(const at::Tensor& scores,int64_t topk) {
    const auto meta=decode_topk_threshold_metadata({scores,topk});
    if(Fake)return at::empty(meta[0].shape,scores.options().dtype(at::kInt));
    TORCH_CHECK(registered&&scores.device().type()==at::kHPU);
    auto descriptor=habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor(decode_topk_threshold_schema);
    return descriptor.execute({scores,topk}).at(0);
}
template<bool Fake> at::Tensor decode_topk_emit(const at::Tensor& meta,const at::Tensor& blocks,
    const at::Tensor& requests,const at::Tensor& visible,int64_t topk,int64_t spb) {
    const auto out_meta=decode_topk_emit_metadata({meta,blocks,requests,visible,topk,spb});
    if(Fake)return at::empty(out_meta[0].shape,meta.options().dtype(at::kInt));
    TORCH_CHECK(registered&&meta.device().type()==at::kHPU);
    auto descriptor=habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor(decode_topk_emit_schema);
    return descriptor.execute({meta,blocks,requests,visible,topk,spb}).at(0);
}
template<bool Fake> at::Tensor decode_topk_threshold2(const at::Tensor& scores,
    const at::Tensor& blocks,const at::Tensor& requests,const at::Tensor& visible,
    int64_t topk,int64_t spb) {
    const auto meta=decode_topk_threshold2_metadata({scores,blocks,requests,visible,topk,spb});
    if(Fake)return at::empty(meta[0].shape,scores.options().dtype(at::kInt));
    TORCH_CHECK(registered&&scores.device().type()==at::kHPU);
    auto descriptor=habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor(decode_topk_threshold2_schema);
    return descriptor.execute({scores,blocks,requests,visible,topk,spb}).at(0);
}
template<bool Fake> at::Tensor decode_topk_emit2(const at::Tensor& meta,const at::Tensor& blocks,
    const at::Tensor& requests,const at::Tensor& visible,int64_t topk,int64_t spb) {
    const auto out_meta=decode_topk_emit2_metadata({meta,blocks,requests,visible,topk,spb});
    if(Fake)return at::empty(out_meta[0].shape,meta.options().dtype(at::kInt));
    TORCH_CHECK(registered&&meta.device().type()==at::kHPU);
    auto descriptor=habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor(decode_topk_emit2_schema);
    return descriptor.execute({meta,blocks,requests,visible,topk,spb}).at(0);
}
template<bool Fake,bool F32,bool Reduce> at::Tensor decode_index_op(const at::Stack& s) {
    const auto in_type=F32?at::kFloat:at::kBFloat16;
    const auto out_type=Reduce?at::kFloat:(F32?at::kFloat:at::kInt);
    const int64_t out_width=(!Reduce&&!F32)?64:128;
    const auto meta=Reduce?decode_index_reduce_metadata(s,in_type)
                         :decode_index_gather_metadata(s,out_type,out_width,!F32);
    const auto& x=s.at(0).toTensor();
    if(Fake)return at::empty(meta[0].shape,x.options().dtype(out_type));
    TORCH_CHECK(registered&&x.device().type()==at::kHPU);
    const auto* schema=Reduce?(F32?decode_index_reduce_f32_schema:decode_index_reduce_bf16_schema)
                              :(F32?decode_index_gather_f32_schema:decode_index_gather_bf16_schema);
    auto descriptor=habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor(schema);
    return descriptor.execute(s).at(0);
}
template<bool Fake> at::Tensor decode_index_gather_f32(const at::Tensor& cache,
    const at::Tensor& blocks,const at::Tensor& requests,int64_t width,int64_t spb) {
    return decode_index_op<Fake,true,false>({cache,blocks,requests,width,spb});
}
template<bool Fake> at::Tensor decode_index_gather_bf16(const at::Tensor& cache,
    const at::Tensor& blocks,const at::Tensor& requests,int64_t width,int64_t spb) {
    return decode_index_op<Fake,false,false>({cache,blocks,requests,width,spb});
}
template<bool Fake> at::Tensor decode_index_reduce_f32(const at::Tensor& part,
    const at::Tensor& weights,const at::Tensor& blocks,const at::Tensor& requests,
    const at::Tensor& visible,int64_t width,int64_t spb) {
    return decode_index_op<Fake,true,true>({part,weights,blocks,requests,visible,width,spb});
}
template<bool Fake> at::Tensor decode_index_reduce_bf16(const at::Tensor& part,
    const at::Tensor& weights,const at::Tensor& blocks,const at::Tensor& requests,
    const at::Tensor& visible,int64_t width,int64_t spb) {
    return decode_index_op<Fake,false,true>({part,weights,blocks,requests,visible,width,spb});
}
}
TORCH_LIBRARY_FRAGMENT(custom_op,m) {
    m.def("custom_deepseek_v41_index_scores_gaudi2(Tensor query, Tensor weights, Tensor cache, Tensor pages, Tensor position, Tensor candidates, int ratio, int reindex, int capacity, int local_heads=16) -> (Tensor, Tensor)");
    m.def("custom_deepseek_v41_index_scores_decoded_gaudi2(Tensor query, Tensor weights, Tensor cache, Tensor pages, Tensor position, Tensor candidates, int ratio, int reindex, int capacity, int local_heads=16) -> (Tensor, Tensor)");
    m.def("custom_deepseek_v41_index_threshold_gaudi2(Tensor scores, Tensor position, int ratio, int reindex, int blocks, int variant=0) -> Tensor");
    m.def("custom_deepseek_v41_index_emit_gaudi2(Tensor scores, Tensor position, Tensor candidates, Tensor metadata, int ratio, int reindex, int blocks) -> Tensor");
    m.def("custom_deepseek_v41_index_reduce_bf16_gaudi2(Tensor raw_scores, Tensor weights, Tensor positions, int ratio, int local_heads=16) -> Tensor");
    m.def("custom_deepseek_v41_decode_topk_threshold_gaudi2(Tensor scores, int topk) -> Tensor");
    m.def("custom_deepseek_v41_decode_topk_emit_gaudi2(Tensor metadata, Tensor block_table, Tensor token_request, Tensor visible, int topk, int states_per_block) -> Tensor");
    m.def("custom_deepseek_v41_decode_topk_threshold2_gaudi2(Tensor scores, Tensor block_table, Tensor token_request, Tensor visible, int topk, int states_per_block) -> Tensor");
    m.def("custom_deepseek_v41_decode_topk_emit2_gaudi2(Tensor metadata, Tensor block_table, Tensor token_request, Tensor visible, int topk, int states_per_block) -> Tensor");
    m.def("custom_deepseek_v41_decode_index_gather_f32_gaudi2(Tensor cache, Tensor block_table, Tensor token_request, int width, int states_per_block) -> Tensor");
    m.def("custom_deepseek_v41_decode_index_gather_bf16_gaudi2(Tensor cache, Tensor block_table, Tensor token_request, int width, int states_per_block) -> Tensor");
    m.def("custom_deepseek_v41_decode_index_reduce_f32_gaudi2(Tensor part, Tensor weights, Tensor block_table, Tensor token_request, Tensor visible, int width, int states_per_block) -> Tensor");
    m.def("custom_deepseek_v41_decode_index_reduce_bf16_gaudi2(Tensor part, Tensor weights, Tensor block_table, Tensor token_request, Tensor visible, int width, int states_per_block) -> Tensor");
}
TORCH_LIBRARY_IMPL(custom_op,HPU,m) {
    m.impl("custom_deepseek_v41_index_scores_gaudi2",score<false>);
    m.impl("custom_deepseek_v41_index_scores_decoded_gaudi2",score_decoded<false>);
    m.impl("custom_deepseek_v41_index_threshold_gaudi2",threshold<false>);
    m.impl("custom_deepseek_v41_index_emit_gaudi2",emit<false>);
    m.impl("custom_deepseek_v41_index_reduce_bf16_gaudi2",reduce<false>);
    m.impl("custom_deepseek_v41_decode_topk_threshold_gaudi2",decode_topk_threshold<false>);
    m.impl("custom_deepseek_v41_decode_topk_emit_gaudi2",decode_topk_emit<false>);
    m.impl("custom_deepseek_v41_decode_topk_threshold2_gaudi2",decode_topk_threshold2<false>);
    m.impl("custom_deepseek_v41_decode_topk_emit2_gaudi2",decode_topk_emit2<false>);
    m.impl("custom_deepseek_v41_decode_index_gather_f32_gaudi2",decode_index_gather_f32<false>);
    m.impl("custom_deepseek_v41_decode_index_gather_bf16_gaudi2",decode_index_gather_bf16<false>);
    m.impl("custom_deepseek_v41_decode_index_reduce_f32_gaudi2",decode_index_reduce_f32<false>);
    m.impl("custom_deepseek_v41_decode_index_reduce_bf16_gaudi2",decode_index_reduce_bf16<false>);
}
TORCH_LIBRARY_IMPL(custom_op,Meta,m) {
    m.impl("custom_deepseek_v41_index_scores_gaudi2",score<true>);
    m.impl("custom_deepseek_v41_index_scores_decoded_gaudi2",score_decoded<true>);
    m.impl("custom_deepseek_v41_index_threshold_gaudi2",threshold<true>);
    m.impl("custom_deepseek_v41_index_emit_gaudi2",emit<true>);
    m.impl("custom_deepseek_v41_index_reduce_bf16_gaudi2",reduce<true>);
    m.impl("custom_deepseek_v41_decode_topk_threshold_gaudi2",decode_topk_threshold<true>);
    m.impl("custom_deepseek_v41_decode_topk_emit_gaudi2",decode_topk_emit<true>);
    m.impl("custom_deepseek_v41_decode_topk_threshold2_gaudi2",decode_topk_threshold2<true>);
    m.impl("custom_deepseek_v41_decode_topk_emit2_gaudi2",decode_topk_emit2<true>);
    m.impl("custom_deepseek_v41_decode_index_gather_f32_gaudi2",decode_index_gather_f32<true>);
    m.impl("custom_deepseek_v41_decode_index_gather_bf16_gaudi2",decode_index_gather_bf16<true>);
    m.impl("custom_deepseek_v41_decode_index_reduce_f32_gaudi2",decode_index_reduce_f32<true>);
    m.impl("custom_deepseek_v41_decode_index_reduce_bf16_gaudi2",decode_index_reduce_bf16<true>);
}
