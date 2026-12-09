#include "qairt-cache.h"
#include "qairt-target.h"
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <thread>

using namespace ggml::qairt;
static void require(bool value, const char * message) { if (!value) { throw std::runtime_error(message); } }
int main() {
    const auto root = std::filesystem::temp_directory_path() / ("qairt-cache-store-test-" +
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    try {
        require(digest_name(digest_bytes({"abc",3})) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", "SHA256 known vector");
        cache_store store(root, 1024 * 1024);
        const auto key = digest_bytes({"family",6});
        require(!store.load(key).ok() && !std::filesystem::exists(root), "Readonly miss must not mutate disk");
        const std::vector<uint8_t> binary {1,2,3,4}, recipe {5,6,7};
        require(store.publish(key,{binary.data(),binary.size()},{recipe.data(),recipe.size()}).ok(), "Publish complete generation");
        auto hit = store.load(key);
        require(hit.ok() && *hit.value().binary == binary && hit.value().recipes == recipe, "Restore exact bytes");
        bool writer1 = false, writer2 = false;
        std::thread a([&]{ writer1=store.publish(key,{binary.data(),binary.size()},{recipe.data(),recipe.size()}).ok(); });
        std::thread b([&]{ writer2=store.publish(key,{binary.data(),binary.size()},{recipe.data(),recipe.size()}).ok(); });
        a.join(); b.join(); require(writer1 && writer2 && store.load(key).ok(), "Concurrent immutable publishers");
        for (const auto & entry : std::filesystem::recursive_directory_iterator(root)) {
            if (entry.path().filename() == "context.bin") {
                std::fstream file(entry.path(),std::ios::binary|std::ios::in|std::ios::out); file.put(9);
            }
        }
        require(!store.load(key).ok(), "Corrupt binary rejected");
        require(store.publish(key,{binary.data(),binary.size()},{recipe.data(),recipe.size()}).ok() && store.load(key).ok(), "Readwrite replaces corrupt generations");
        cache_writer fields;fields.integer(UINT64_MAX);fields.string("tensor");
        cache_reader reader({fields.data.data(),fields.data.size()});
        require(reader.integer()==UINT64_MAX && reader.string(128)=="tensor","Canonical field roundtrip");reader.end();
        for(size_t length=0;length<fields.data.size();++length) {
            bool rejected=false;
            try {cache_reader truncated({fields.data.data(),length});truncated.integer();truncated.string(128);truncated.end();}
            catch(const std::exception &){rejected=true;}
            require(rejected,"Every truncated field rejected");
        }
        auto mutated=key;mutated[0]^=1;require(!store.load(mutated).ok(),"Model identity mutation misses");


        const auto interrupted=root/digest_name(key)/"tmp-interrupted";
        std::filesystem::create_directory(interrupted);
        std::ofstream(interrupted/"context.bin",std::ios::binary).put(0);
        require(store.load(key).ok(),"Interrupted publication is never read");
        const auto bounded_root=root/"bounded";
        cache_store bounded(bounded_root,1024);std::vector<uint8_t> larger(400,42);
        for(const char * family:{"one","two","three"}) {
            const auto id=digest_bytes({family,std::strlen(family)});
            require(bounded.publish(id,{larger.data(),larger.size()},{recipe.data(),recipe.size()}).ok(),"Whole-generation eviction");
        }
        uint64_t disk=0;for(const auto & file:std::filesystem::recursive_directory_iterator(bounded_root)){if(file.is_regular_file()){disk+=file.file_size();}}
        require(disk<=1024,"Accumulated disk budget enforced");
        _putenv_s("GGML_QAIRT_LIBRARY_DIR",R"(C:\QNN-test)");
        const wchar_t * appdata = _wgetenv(L"LOCALAPPDATA");
        const std::wstring saved_appdata = appdata ? appdata : L"";
        for (const char * option : {"GGML_QAIRT_SINGLE_GRAPH", "GGML_QAIRT_GRAPH_SIZE_FACTOR", "GGML_QAIRT_RESIDUAL_SUM", "GGML_QAIRT_LM_HEAD_FP16", "GGML_QAIRT_CACHE_MODE", "GGML_QAIRT_CACHE_DIR", "GGML_QAIRT_CACHE_DISK_BUDGET_MB"}) {
            _putenv_s(option, "");
        }
        _wputenv_s(L"LOCALAPPDATA", L"C:\\QAIRT-test-appdata");
        auto defaults = config_parser::from_environment();
        require(defaults.ok(), "Default configuration is valid without a cache-directory override");
        require(defaults.value().single_graph && defaults.value().graph_size_factor == 16 && defaults.value().residual_sum && defaults.value().lm_head_fp16,
                "Default full-model HTP configuration");
        require(defaults.value().persistent_cache == cache_mode::readwrite && defaults.value().cache_supported(), "Persistent caching enabled by default");
        require(defaults.value().cache_directory == std::filesystem::path(L"C:\\QAIRT-test-appdata") / "ggml-qairt" / "model-cache", "Default per-user cache directory");
        _putenv_s("GGML_QAIRT_SINGLE_GRAPH", "1");
        _putenv_s("GGML_QAIRT_GRAPH_SIZE_FACTOR", "not-a-factor");
        require(config_parser::from_environment().ok(), "Single graph ignores the partition factor");
        _putenv_s("GGML_QAIRT_SINGLE_GRAPH", "0");
        _putenv_s("GGML_QAIRT_GRAPH_SIZE_FACTOR", "2");
        _putenv_s("GGML_QAIRT_RESIDUAL_SUM", "0");
        _putenv_s("GGML_QAIRT_LM_HEAD_FP16", "0");
        _putenv_s("GGML_QAIRT_CACHE_MODE", "off");
        _wputenv_s(L"LOCALAPPDATA", L"relative");
        auto overrides = config_parser::from_environment();
        require(overrides.ok() && !overrides.value().single_graph && overrides.value().graph_size_factor == 2 && !overrides.value().residual_sum && !overrides.value().lm_head_fp16,
                "Explicit overrides supersede defaults");
        require(overrides.value().persistent_cache == cache_mode::off && overrides.value().cache_directory.empty(), "Disabled cache skips default directory resolution");
        _putenv_s("GGML_QAIRT_CACHE_MODE", "readwrite");
        require(!config_parser::from_environment().ok(), "Relative default cache directory rejected");
        _wputenv_s(L"LOCALAPPDATA", L"");
        require(!config_parser::from_environment().ok(), "Missing per-user cache directory requires an explicit override");
        _wputenv_s(L"GGML_QAIRT_CACHE_DIR", L"C:\\QNN-cache-test");
        require(config_parser::from_environment().ok(), "Explicit cache directory works without LOCALAPPDATA");
        _wputenv_s(L"LOCALAPPDATA", saved_appdata.c_str());
        for (const char * option : {"GGML_QAIRT_SINGLE_GRAPH", "GGML_QAIRT_GRAPH_SIZE_FACTOR", "GGML_QAIRT_RESIDUAL_SUM", "GGML_QAIRT_LM_HEAD_FP16"}) {
            _putenv_s(option, "");
        }
        _putenv_s("GGML_QAIRT_CACHE_MODE","bad");require(!config_parser::from_environment().ok(),"Invalid cache mode rejected");
        _putenv_s("GGML_QAIRT_CACHE_MODE","readonly");_putenv_s("GGML_QAIRT_CACHE_DIR","relative");require(!config_parser::from_environment().ok(),"Relative cache path rejected");
        _putenv_s("GGML_QAIRT_CACHE_DIR",R"(C:\QNN-cache-test)");_putenv_s("GGML_QAIRT_CACHE_DISK_BUDGET_MB","0");require(!config_parser::from_environment().ok(),"Zero disk budget rejected");
        _putenv_s("GGML_QAIRT_CACHE_DISK_BUDGET_MB","8192");auto readonly=config_parser::from_environment();
        require(readonly.ok() && readonly.value().persistent_cache==cache_mode::readonly,"Readonly mode parsed");
        _putenv_s("GGML_QAIRT_CACHE_MODE","off");_putenv_s("GGML_QAIRT_CACHE_DISK_BUDGET_MB","bad");_putenv_s("GGML_QAIRT_CACHE_DIR","relative");
        auto off=config_parser::from_environment();require(off.ok() && off.value().cache_directory.empty(),"Off ignores cache-only configuration");
        cache_writer inventory; inventory.integer(UINT32_MAX);
        cache_reader corrupt_inventory({inventory.data.data(), inventory.data.size()});
        bool truncated_inventory = false;
        try { corrupt_inventory.count(UINT32_MAX, 8); } catch (const std::exception &) { truncated_inventory = true; }
        require(truncated_inventory, "Large recipe counts require enough serialized bytes");
        cache_writer large_inventory; large_inventory.integer(4097);
        for (size_t i = 0; i < 4097; ++i) { large_inventory.integer(i); }
        cache_reader valid_inventory({large_inventory.data.data(), large_inventory.data.size()});
        require(valid_inventory.count(UINT32_MAX, 8) == 4097, "Recipe inventory independent of old model-size limits");
        for (size_t i = 0; i < 4097; ++i) { require(valid_inventory.integer() == i, "Large inventory contents"); }
        valid_inventory.end();
        cache_store tiny(root / "tiny", 1);
        require(!tiny.publish(key,{binary.data(),binary.size()},{recipe.data(),recipe.size()}).ok(), "Disk budget enforced");
        std::filesystem::remove_all(root);
        std::cout << "QAIRT cache store tests passed\n";
        return 0;
    } catch (const std::exception & error) {
        std::error_code ignored; std::filesystem::remove_all(root,ignored);
        std::cerr << error.what() << '\n'; return 1;
    }
}
