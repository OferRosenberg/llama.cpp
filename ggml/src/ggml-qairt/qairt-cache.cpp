#include "qairt-cache.h"
#define NOMINMAX
#include <windows.h>
#include <bcrypt.h>
#include <algorithm>
#include <atomic>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace ggml::qairt {
namespace {
constexpr uint64_t binary_limit = uint64_t(4) * 1024 * 1024 * 1024;
constexpr size_t recipe_limit = 16 * 1024 * 1024;
constexpr size_t chunk_size = 1024 * 1024;
constexpr uint64_t manifest_magic = 0x3145484341435151ULL;
void require(bool condition, const char * message) { if (!condition) { throw std::runtime_error(message); } }
bool valid_name(const std::string & name) {
    return name.size()==64 && std::all_of(name.begin(),name.end(),[](char c){return (c>='0'&&c<='9')||(c>='a'&&c<='f');});
}
std::vector<uint8_t> read_file(const std::filesystem::path & path, uint64_t limit, sha256 * hash = nullptr) {
    const auto size = std::filesystem::file_size(path);
    require(size && size<=limit && size<=SIZE_MAX,"Cache file size exceeds limit");
    std::ifstream file(path,std::ios::binary);
    require(bool(file),"Cache file open failed");
    std::vector<uint8_t> bytes(static_cast<size_t>(size));
    for(size_t offset=0;offset<bytes.size();) {
        const auto count=std::min(chunk_size,bytes.size()-offset);
        file.read(reinterpret_cast<char *>(bytes.data()+offset),count);
        require(bool(file),"Cache file truncated");
        if(hash){hash->update({bytes.data()+offset,count});}
        offset+=count;
    }
    require(file.peek()==std::char_traits<char>::eof(),"Cache file changed during read");
    return bytes;
}
class writer_lock final {
public:
    explicit writer_lock(const std::filesystem::path & root) {
        for(size_t attempt=0;attempt<500;++attempt) {
            handle_=CreateFileW((root/L"writer.lock").c_str(),GENERIC_READ|GENERIC_WRITE,0,nullptr,OPEN_ALWAYS,FILE_ATTRIBUTE_NORMAL,nullptr);
            if(handle_!=INVALID_HANDLE_VALUE){return;}
            require(GetLastError()==ERROR_SHARING_VIOLATION,"Cache writer lock failed");Sleep(10);
        }
        throw std::runtime_error("Cache writer lock timeout");
    }
    ~writer_lock(){if(handle_!=INVALID_HANDLE_VALUE){CloseHandle(handle_);}}
private:
    HANDLE handle_=INVALID_HANDLE_VALUE;
};
void reserve_disk(const std::filesystem::path & root,uint64_t additional,uint64_t budget) {
    struct generation {std::filesystem::path path;std::filesystem::file_time_type time;uint64_t bytes;};
    std::vector<generation> entries;uint64_t retained=0;size_t families=0;
    const auto canonical_root=std::filesystem::canonical(root);
    for(const auto & family:std::filesystem::directory_iterator(root)) {
        if(!valid_name(family.path().filename().string()) || !family.is_directory()){continue;}
        require(!family.is_symlink() && ++families<=512,"Invalid or excessive cache families");
        if(std::filesystem::exists(family.path()/L"current")){retained+=std::filesystem::file_size(family.path()/L"current");}
        for(const auto & item:std::filesystem::directory_iterator(family.path())) {
            if(!valid_name(item.path().filename().string()) || !item.is_directory()){continue;}
            require(!item.is_symlink() && entries.size()<512,"Invalid or excessive cache generations");
            const auto resolved=std::filesystem::canonical(item.path());
            require(resolved.parent_path().parent_path()==canonical_root,"Cache generation escapes root");
            uint64_t bytes=0;
            for(const auto & file:std::filesystem::directory_iterator(item.path())) {
                require(file.is_regular_file() && !file.is_symlink(),"Unexpected cache generation contents");
                bytes+=file.file_size();
            }
            retained+=bytes;entries.push_back({resolved,item.last_write_time(),bytes});
        }
    }
    std::sort(entries.begin(),entries.end(),[](const auto & a,const auto & b){return a.time<b.time;});
    for(const auto & entry:entries) {
        if(additional<=budget && retained<=budget-additional){break;}
        std::filesystem::remove_all(entry.path);retained-=entry.bytes;
    }
    require(additional<=budget && retained<=budget-additional,"Cache disk budget exhausted");
}
void write_file(const std::filesystem::path & path, buffer_view_const bytes) {
    HANDLE file=CreateFileW(path.c_str(),GENERIC_WRITE,0,nullptr,CREATE_NEW,FILE_ATTRIBUTE_NORMAL,nullptr);
    require(file!=INVALID_HANDLE_VALUE,"Cache file creation failed");
    bool success=true;
    for(size_t offset=0;offset<bytes.bytes && success;) {
        const DWORD count=DWORD(std::min(chunk_size,bytes.bytes-offset)); DWORD written=0;
        success=WriteFile(file,static_cast<const uint8_t *>(bytes.data)+offset,count,&written,nullptr) && written==count;
        offset+=written;
    }
    success=success && FlushFileBuffers(file); const bool closed=CloseHandle(file);
    require(success && closed,"Cache file write/flush failed");
}
}
struct sha256::state {
    BCRYPT_ALG_HANDLE algorithm=nullptr;
    BCRYPT_HASH_HANDLE hash=nullptr;
    std::vector<uint8_t> object;
    ~state(){if(hash){BCryptDestroyHash(hash);}if(algorithm){BCryptCloseAlgorithmProvider(algorithm,0);}}
};
sha256::sha256() : state_(std::make_unique<state>()) {
    require(BCryptOpenAlgorithmProvider(&state_->algorithm,BCRYPT_SHA256_ALGORITHM,nullptr,0)>=0,"SHA256 provider failed");
    DWORD length=0,written=0;
    require(BCryptGetProperty(state_->algorithm,BCRYPT_OBJECT_LENGTH,reinterpret_cast<PUCHAR>(&length),sizeof(length),&written,0)>=0,"SHA256 object size failed");
    state_->object.resize(length);
    require(BCryptCreateHash(state_->algorithm,&state_->hash,state_->object.data(),length,nullptr,0,0)>=0,"SHA256 create failed");
}
sha256::~sha256() = default;
void sha256::update(buffer_view_const bytes) {
    require(state_->hash && (!bytes.bytes || bytes.data),"Invalid SHA256 input");
    for(size_t offset=0;offset<bytes.bytes;) {
        const auto count=ULONG(std::min(chunk_size,bytes.bytes-offset));
        require(BCryptHashData(state_->hash,const_cast<PUCHAR>(static_cast<const uint8_t *>(bytes.data)+offset),count,0)>=0,"SHA256 update failed");
        offset+=count;
    }
}
cache_digest sha256::finish() {
    cache_digest digest {};
    require(state_->hash && BCryptFinishHash(state_->hash,digest.data(),ULONG(digest.size()),0)>=0,"SHA256 finish failed");
    BCryptDestroyHash(state_->hash); state_->hash=nullptr; return digest;
}
cache_digest digest_bytes(buffer_view_const bytes) { sha256 hash; hash.update(bytes); return hash.finish(); }
std::string digest_name(const cache_digest & digest) {
    constexpr char digits[]="0123456789abcdef"; std::string name; name.reserve(64);
    for(auto byte:digest){name+=digits[byte>>4];name+=digits[byte&15];} return name;
}
void cache_writer::integer(uint64_t value) { for(int i=0;i<8;++i){data.push_back(uint8_t(value>>(i*8)));} }
void cache_writer::bytes(buffer_view_const value) {
    require(value.bytes<=recipe_limit && (!value.bytes || value.data),"Cache field exceeds limit");
    integer(value.bytes);
    if(value.bytes){const auto * p=static_cast<const uint8_t *>(value.data);data.insert(data.end(),p,p+value.bytes);}
    require(data.size()<=recipe_limit+1024,"Cache manifest exceeds limit");
}
void cache_writer::string(const std::string & value) { bytes({value.data(),value.size()}); }
cache_reader::cache_reader(buffer_view_const bytes) : data_(static_cast<const uint8_t *>(bytes.data)),size_(bytes.bytes) {
    require(data_ || !size_,"Null cache record");
}
uint64_t cache_reader::integer() {
    require(size_-cursor_>=8,"Truncated cache field"); uint64_t value=0;
    for(int i=0;i<8;++i){value|=uint64_t(data_[cursor_++])<<(i*8);} return value;
}
size_t cache_reader::count(size_t limit, size_t minimum_item_bytes) {
    const auto value = integer(); require(value <= limit, "Cache count exceeds limit");
    require(!minimum_item_bytes || value <= (size_ - cursor_) / minimum_item_bytes, "Truncated cache inventory");
    return size_t(value);
}
std::vector<uint8_t> cache_reader::bytes(size_t limit) {
    const auto size=count(limit);require(size<=size_-cursor_,"Truncated cache byte field");
    std::vector<uint8_t> value(data_+cursor_,data_+cursor_+size);cursor_+=size;return value;
}
std::string cache_reader::string(size_t limit) {
    const auto value=bytes(limit);std::string text(value.begin(),value.end());
    require(text.find('\0')==std::string::npos,"Embedded null in cache name");return text;
}
void cache_reader::end() const { require(cursor_==size_,"Trailing cache data"); }
result<cache_artifact> cache_store::load(const cache_digest & family) const {
    try {
        const auto directory=root_/digest_name(family);
        const auto pointer=read_file(directory/L"current",64);
        const std::string generation(pointer.begin(),pointer.end());require(valid_name(generation),"Invalid cache generation");
        const auto manifest=read_file(directory/generation/L"manifest.bin",recipe_limit+1024);
        require(digest_name(digest_bytes({manifest.data(),manifest.size()}))==generation,"Manifest integrity mismatch");
        cache_reader reader({manifest.data(),manifest.size()});
        require(reader.integer()==manifest_magic && reader.integer()==2,"Unsupported cache schema");
        const auto identity=reader.bytes(32); require(identity==std::vector<uint8_t>(family.begin(),family.end()),"Cache identity mismatch");
        const auto size=reader.integer();require(size && size<=binary_limit && size<=budget_,"Binary exceeds cache budget");
        const auto expected=reader.bytes(32);require(expected.size()==32,"Invalid binary digest");
        auto recipes=reader.bytes(recipe_limit);reader.integer();reader.integer();reader.integer();reader.end();
        sha256 hash;auto binary=read_file(directory/generation/L"context.bin",std::min(binary_limit,budget_),&hash);
        const auto actual=hash.finish();
        require(binary.size()==size && expected==std::vector<uint8_t>(actual.begin(),actual.end()),"Binary integrity mismatch");
        cache_artifact artifact {std::make_shared<const std::vector<uint8_t>>(std::move(binary)),std::move(recipes)};
        return result<cache_artifact>::success(std::move(artifact));
    } catch(const std::exception & error) {
        return result<cache_artifact>::failure(host_error(error_stage::binary_restore,"cache read",error.what()));
    }
}
status cache_store::publish(const cache_digest & family, buffer_view_const binary, buffer_view_const recipes) const {
    std::filesystem::path temporary,pointer;
    try {
        require(binary.data && binary.bytes && binary.bytes<=binary_limit && binary.bytes<=budget_,"Binary exceeds cache budget");
        const auto hash=digest_bytes(binary);
        cache_writer manifest;manifest.integer(manifest_magic);manifest.integer(2);
        manifest.bytes({family.data(),family.size()});manifest.integer(binary.bytes);manifest.bytes({hash.data(),hash.size()});manifest.bytes(recipes);
        static std::atomic<uint64_t> sequence {0};const auto nonce=++sequence;
        FILETIME time;GetSystemTimePreciseAsFileTime(&time);
        manifest.integer((uint64_t(time.dwHighDateTime)<<32)|time.dwLowDateTime);manifest.integer(GetCurrentProcessId());manifest.integer(nonce);
        require(binary.bytes+64<=budget_ && manifest.data.size()<=budget_-binary.bytes-64,"Generation exceeds cache budget");
        const auto generation=digest_name(digest_bytes({manifest.data.data(),manifest.data.size()}));
        const auto directory=root_/digest_name(family);
        std::filesystem::create_directories(directory);
        writer_lock lock(root_);
        reserve_disk(root_,binary.bytes+manifest.data.size()+(std::filesystem::exists(directory/L"current")?0:64),budget_);
        const auto suffix=std::to_string(GetCurrentProcessId())+"-"+std::to_string(GetTickCount64())+"-"+std::to_string(nonce);
        temporary=directory/("tmp-"+suffix);std::filesystem::create_directory(temporary);
        write_file(temporary/L"context.bin",binary);write_file(temporary/L"manifest.bin",{manifest.data.data(),manifest.data.size()});
        const auto destination=directory/generation;
        if(!MoveFileExW(temporary.c_str(),destination.c_str(),MOVEFILE_WRITE_THROUGH)) {
            require(std::filesystem::is_directory(destination),"Atomic generation publication failed");
            const auto existing=read_file(destination/L"manifest.bin",recipe_limit+1024);
            require(existing==manifest.data,"Cache generation collision");std::filesystem::remove_all(temporary);
        }
        temporary.clear();pointer=directory/("index-"+suffix);
        write_file(pointer,{generation.data(),generation.size()});
        require(MoveFileExW(pointer.c_str(),(directory/L"current").c_str(),MOVEFILE_REPLACE_EXISTING|MOVEFILE_WRITE_THROUGH),"Atomic index publication failed");
        pointer.clear();return status::success();
    } catch(const std::exception & error) {
        std::error_code ignored;
        if(!temporary.empty()){std::filesystem::remove_all(temporary,ignored);}
        if(!pointer.empty()){std::filesystem::remove(pointer,ignored);}
        return status::failure(host_error(error_stage::binary_restore,"cache publish",error.what()));
    }
}
}
