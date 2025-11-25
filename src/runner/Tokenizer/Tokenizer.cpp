#include "Tokenizer.hpp"

#include "httplib.h"
#include "http_utils.hpp"
#include "json.hpp"

#include "sample_log.h"
#include "string_utility.hpp"
#include "memory_utils.hpp"

class Tokenizer_Http : public BaseTokenizer
{
    std::shared_ptr<httplib::Client> cli;
    bool _b_bos, _b_eos;

    std::string base_url;

    int bos_id, eos_id;
    int img_start_token, img_context_token, video_context_token;
    std::string uid;

private:
    /* data */
public:
    bool Init(std::string model_path = "http://localhost:8080", bool b_bos = true, bool b_eos = false) override
    {
        base_url = model_path;
        if (!test_connect_http(base_url, 60))
        {
            ALOGE("connect %s failed", base_url.c_str());
            return false;
        }
        else
        {
            ALOGI("connect %s ok", base_url.c_str());
        }

        try
        {
            cli = std::make_shared<httplib::Client>(base_url);
            cli->set_connection_timeout(10);
            cli->set_read_timeout(10);
            cli->set_write_timeout(10);
            cli->set_keep_alive(true);
            getUid();
            printf("uid: %s\r\n", uid.c_str());

            {
                auto ret = cli->Get("/bos_id?uid=" + this->uid);
                auto rep = ret.value();
                if (rep.status != 200)
                {
                    ALOGE("get bos_id failed, status: %d", rep.status);
                    return false;
                }
                nlohmann::json j = nlohmann::json::parse(rep.body);
                bos_id = j["bos_id"];
            }

            {
                auto ret = cli->Get("/eos_id?uid=" + this->uid);
                auto rep = ret.value();
                if (rep.status != 200)
                {
                    ALOGE("get eos_id failed, status: %d", rep.status);
                    return false;
                }
                nlohmann::json j = nlohmann::json::parse(rep.body);
                eos_id = j["eos_id"];
            }
            printf("bos_id: %d, eos_id: %d\n", bos_id, eos_id);

            {
                auto ret = cli->Get("/img_start_token?uid=" + this->uid);
                auto rep = ret.value();
                if (rep.status != 200)
                {
                    ALOGE("get img_start_token failed, status: %d", rep.status);
                    return false;
                }
                nlohmann::json j = nlohmann::json::parse(rep.body);
                img_start_token = j["img_start_token"];
            }
            printf("img_start_token: %d\n", img_start_token);

            {
                auto ret = cli->Get("/img_context_token?uid=" + this->uid);
                auto rep = ret.value();
                if (rep.status != 200)
                {
                    ALOGE("get img_context_token failed, status: %d", rep.status);
                    return false;
                }
                nlohmann::json j = nlohmann::json::parse(rep.body);
                img_context_token = j["img_context_token"];
            }
            printf("img_context_token: %d\n", img_context_token);

            {
                auto ret = cli->Get("/video_context_token?uid=" + this->uid);
                auto rep = ret.value();
                if (rep.status != 200)
                {
                    ALOGE("get video_context_token failed, status: %d", rep.status);
                    return false;
                }
                nlohmann::json j = nlohmann::json::parse(rep.body);
                video_context_token = j["video_context_token"];
            }
            printf("video_context_token: %d\n", video_context_token);
        }
        catch (const std::exception &e)
        {
            std::cerr << e.what() << '\n';
            return false;
        }

        this->_b_bos = b_bos;
        this->_b_eos = b_eos;
        return true;
    }

    bool getUid()
    {
        auto ret = cli->Get("/get_uid?tokenizer_type=qwen3-vl");
        auto rep = ret.value();
        if (rep.status != 200)
        {
            ALOGE("get get_uid failed, status: %d", rep.status);
            return false;
        }

        try
        {
            nlohmann::json j = nlohmann::json::parse(rep.body);
            uid = j["uid"];
        }
        catch (const std::exception &e)
        {
            ALOGE("json parse failed: %s", e.what());
            ALOGE("%s", rep.body.c_str());
            return false;
        }
        return true;
    }

    bool Encode(std::string input, std::vector<int> &output, ImageInfo img_info) override
    {
        nlohmann::json j;
        j["text"] = input;
        j["img_prompt"] = img_info.img_prompt;
        j["imgsz"] = img_info.imgsz;
        j["video_prompt"] = img_info.video_prompt;
        j["num_img"] = img_info.num_img;
        j["img_token_num"] = img_info.img_token_num;
        j["uid"] = this->uid;
        auto ret = cli->Post("/encode", j.dump(), "application/json");
        auto rep = ret.value();
        if (rep.status != 200)
        {
            // 400 and Invalid uid in body
            if(rep.status == 400 && rep.body.find("Invalid uid") != std::string::npos)
            {
                ALOGW("encode failed, Invalid uid, try to get new uid");
                if(!getUid())
                {
                    ALOGE("get new uid failed");
                    return false;
                }
                // retry encode with new uid
                return Encode(input, output, img_info);
            }
            ALOGE("encode failed, status: %d", rep.status);
            return false;
        }
        nlohmann::json j2;
        try
        {
            j2 = nlohmann::json::parse(rep.body);
        }
        catch (const std::exception &e)
        {
            ALOGE("json parse failed: %s", e.what());
            ALOGE("%s", rep.body.c_str());
            return false;
        }

        std::vector<int> out = j2["token_ids"];
        output = out;
        // output = sp->encode(input, 1024);
        if (_b_bos)
        {
            output.insert(output.begin(), bos_id);
        }
        if (_b_eos)
        {
            output.push_back(eos_id);
        }

        return true;
    }

    std::vector<int> Encode(std::string input, ImageInfo img_info) override
    {
        std::vector<int> output;
        Encode(input, output, img_info);
        return output;
    }

    std::string Decode(const std::vector<int> input) override
    {
        int cnt = 2;
        std::string out_str = "";
        while (cnt--)
        {
            nlohmann::json j;
            j["token_ids"] = input;
            j["uid"] = this->uid;
            auto ret = cli->Post("/decode", j.dump(), "application/json");
            auto rep = ret.value();
            if (rep.status != 200)
            {
                // 400 and Invalid uid in body
                if(rep.status == 400 && rep.body.find("Invalid uid") != std::string::npos)
                {
                    ALOGW("decode failed, Invalid uid, try to get new uid");
                    if(!getUid())
                    {
                        ALOGE("get new uid failed");
                        return "";
                    }
                    // retry decode with new uid
                    continue;
                }
                ALOGE("decode failed, status: %d, try again", rep.status);
                ALOGE("%s", rep.body.c_str());
                usleep(1000 * 1000);
                continue;
            }
            try
            {
                nlohmann::json j2 = nlohmann::json::parse(rep.body);
                out_str = j2["text"];
                break;
            }
            catch (const std::exception &e)
            {
                ALOGE("json parse failed: %s, try again", e.what());
                ALOGE("%s", rep.body.c_str());
                usleep(1000 * 1000);
                continue;
            }
        }
        return out_str;
    }

    bool Reset(std::string system_prompt, std::vector<int> &tokens) override
    {
        nlohmann::json j;
        j["uid"] = uid;
        if (!system_prompt.empty() and system_prompt != "")
        {
            j["system_prompt"] = system_prompt;
        }

        auto ret = cli->Post("/reset", j.dump(), "application/json");
        auto rep = ret.value();
        if (rep.status != 200)
        {
            // 400 and Invalid uid in body
            if(rep.status == 400 && rep.body.find("Invalid uid") != std::string::npos)
            {
                ALOGW("reset failed, Invalid uid, try to get new uid");
                if(!getUid())
                {
                    ALOGE("get new uid failed");
                    return false;
                }
                // retry reset with new uid
                return Reset(system_prompt, tokens);
            }
            ALOGE("reset failed, status: %d", rep.status);
            return false;
        }
        nlohmann::json j_rep = nlohmann::json::parse(rep.body);
        std::vector<int> _token_ids = j_rep["token_ids"];
        tokens = _token_ids;
        return true;
    }

    int GetBosID() override
    {
        return bos_id;
    }

    int GetEosID() override
    {
        return eos_id;
    }

    int GetImgStartID() override
    {
        return img_start_token;
    }

    int GetImgContextID() override
    {
        return img_context_token;
    }
    int GetVideoContextID() override
    {
        return video_context_token;
    }
};

std::shared_ptr<BaseTokenizer> CreateTokenizer(TokenizerType type)
{
    switch (type)
    {
    case TKT_HTTP:
        return std::make_shared<Tokenizer_Http>();
    default:
        ALOGE("unknown tokenizer type: %d", type);
        return nullptr;
    }
}