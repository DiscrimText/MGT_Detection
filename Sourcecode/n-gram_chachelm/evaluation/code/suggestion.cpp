#include "suggestion.h"
#include <stdexcept>
#include <limits>

void Suggestion::Process()
{
    // initilize the statistics
    m_total_number = 0;
    m_mrr = 0.0;
    m_top1_correct = 0;
    m_top5_correct = 0;
    m_top10_correct = 0;
    m_total_prob = 0.0;
    
    if (Data::DEBUG)
    {
        m_fout.open(Data::OUTPUT_FILE.c_str());
        if (!m_fout) throw runtime_error("Cannot open debug output: " + Data::OUTPUT_FILE);
    }

    if (Data::FILES)
    {
        DealFiles();
    }
    else
    {
        Data::CACHE.Clear();
        DealFile(Data::INPUT_FILE);
    }

    if (m_total_number <= 0) throw runtime_error("No tokens evaluated");

    cout << "Total tokens: " << m_total_number << endl;
    if (Data::ENTROPY)
    {
        cout << "Entropy: " << -m_total_prob/m_total_number << endl;
    }
    else
    {
        cout << "Mean reciprocal rank: " << m_mrr/m_total_number << endl;
        cout << "Total top1 accuracy: " << (float)m_top1_correct/m_total_number << endl;
        cout << "Total top5 accuracy: " << (float)m_top5_correct/m_total_number << endl;
        cout << "Total top10 accuracy: " << (float)m_top10_correct/m_total_number << endl;
    }
}

void Suggestion::DealFiles()
{
    ifstream fin_list(Data::INPUT_FILE.c_str());
    if (!fin_list) throw runtime_error("Cannot open input file list: " + Data::INPUT_FILE);

    ofstream fout_file_measures((Data::INPUT_FILE+".file.measures").c_str());
    if (!fout_file_measures) throw runtime_error("Cannot open per-file measures output");

    ifstream fin_scope_list;
    if (Data::USE_RELATED_FILE)
    {
        fin_scope_list.open(Data::SCOPE_FILE.c_str());
        if (!fin_scope_list) throw runtime_error("Cannot open scope list: " + Data::SCOPE_FILE);
    }

    string file_name;
    string scope_file_name;
    while (getline(fin_list, file_name))
    {
        if (!file_name.empty() && file_name[file_name.size()-1] == '\r')
            file_name.erase(file_name.size()-1);
        if (file_name.find_first_not_of(" \t") == string::npos)
            throw runtime_error("Empty path in input file list");

        // Each document starts with an independent local cache. Related
        // file priming, if explicitly requested, occurs after this reset.
        Data::CACHE.Clear();
        if (Data::USE_RELATED_FILE)
        {
            if (!getline(fin_scope_list, scope_file_name))
                throw runtime_error("Missing scope entry for: " + file_name);
            if (!scope_file_name.empty() && scope_file_name[scope_file_name.size()-1] == '\r')
                scope_file_name.erase(scope_file_name.size()-1);
            ReadScope(scope_file_name);
        }

        if (Data::USE_RELATED_FILE)
        {
            for (int i=0; i<(int)m_related_files.size(); ++i)
            {
                Data::CACHE.Build(Data::FILE_DIR + "/" + m_related_files.at(i), Data::CACHE_ORDER);
                if (Data::DEBUG)
                {
                    cout << "related file: " << Data::FILE_DIR + "/" + m_related_files.at(i) << endl;
                    cout << "cache: " << Data::CACHE.m_records.size() << endl;
                }
            }
        }

        DealFile(file_name);

        Data::CACHE.Clear();

        if (Data::ENTROPY)
        {
           fout_file_measures << -m_file_prob/m_file_total_number << endl;
        }
        else
        {
            fout_file_measures << m_file_mrr/m_file_total_number << " ||| "
                               << (float)m_file_top1_correct/m_file_total_number << " ||| "
                              << (float)m_file_top5_correct/m_file_total_number << " ||| "
                               << (float)m_file_top10_correct/m_file_total_number << endl;
        }
    }
    if (fin_list.bad() || !fout_file_measures)
        throw runtime_error("Error reading file list or writing measures");
}

void Suggestion::DealFile(const string& input_file)
{
    // initilize the statistics for each file
    m_file_total_number = 0;
    m_file_mrr = 0.0;
    m_file_top1_correct = 0;
    m_file_top5_correct = 0;
    m_file_top10_correct = 0;
    m_file_prob = 0.0;

    // get the tokens of the input file
    vector<string> tokens;
    tokens.push_back("<s>");
    
    ifstream fin(input_file.c_str());
    if (!fin) throw runtime_error("Cannot open input document: " + input_file);
    string line, token;
    while (getline(fin, line))
    {
        stringstream ss(line);

        while (ss >> token)
        {
            tokens.push_back(token);
        }
    }
    

    if (fin.bad()) throw runtime_error("Error reading input document: " + input_file);
    if (tokens.size() <= 1) throw runtime_error("Empty input document: " + input_file);

    // analysis the tokens
    // common usage
    string prefix, cache_prefix;
    string debug_info;
    int start;

    // for predicting task
    vector<Word> candidates;
    int rank;

    // for calculating the cross entropy
    float prob;

    for (int i=1; i<(int)tokens.size(); i++)
    {
        start = i-(Data::NGRAM_ORDER-1)>0? i-(Data::NGRAM_ORDER-1) : 0;
        Join(tokens, start, i-1, prefix);
        
        if (Data::USE_CACHE)
        {
            // generate new prefix for cache
            start = i-(Data::CACHE_ORDER-1)>0 ? i-(Data::CACHE_ORDER-1) : 0;
            Join(tokens, start, i-1, cache_prefix);
        }

        if (Data::ENTROPY)
        {
            prob = GetProbability(prefix, cache_prefix, tokens.at(i), debug_info);
            m_file_prob += prob;

            if (Data::DEBUG)
            {
                 m_fout << "<bead>" << endl;
                 m_fout << "<ref> " << tokens.at(i) << " </ref>" << endl;
                 m_fout << "<prob> " << prob << " ||| " << debug_info << " </prob>" << endl;
                 m_fout << "</bead>" << endl;
            }
        }
        else
        {

            GetCandidates(prefix, cache_prefix, candidates);
            // for calcuting accuracy
            rank= GetRank(candidates, tokens.at(i));
            if (rank > 0)
            {
                m_file_mrr += 1/(float)rank;
            }
            m_file_top1_correct += Is_in(candidates, tokens.at(i), 1);
            m_file_top5_correct += Is_in(candidates, tokens.at(i), 5);
            m_file_top10_correct += Is_in(candidates, tokens.at(i), 10);
      
            if (Data::DEBUG)
            {
                m_fout << "<bead>" << endl;
                m_fout << "<ref>" << tokens.at(i) << "</ref>" << endl;
                for (int j=0; j<(int)candidates.size(); j++)
                {
                    if (j == 10)
                    {
                        break;
                    }

                    m_fout << "<cand id=" << j+1 << "> " 
                           << candidates.at(j).m_token << " ||| " << candidates.at(j).m_prob 
                           << " ||| " << candidates.at(j).m_debug
                           << " </cand>" << endl;
                }
                m_fout << "</bead>" << endl;
            }
        }
         
        // update the cache
        if (Data::USE_CACHE)
        {
            if (Data::USE_WINDOW_CACHE)
            {
                Data::CACHE.Update(cache_prefix, tokens.at(i), Data::WINDOW_SIZE);
            }
            else
            {
                Data::CACHE.Update(cache_prefix, tokens.at(i));
            }
        }
    }
    
    int num = (int)tokens.size() - 1;
    m_file_total_number = num;
    m_total_number += m_file_total_number;
    
    if (Data::ENTROPY)
    {
        // calcuting the cross entropy
        m_total_prob += m_file_prob;
    }
    else
    {
        // calcuting accuracy
        m_mrr += m_file_mrr;
        m_top1_correct += m_file_top1_correct;
        m_top5_correct += m_file_top5_correct;
        m_top10_correct += m_file_top10_correct;
    }
}



void Suggestion::GetCandidates(const string& prefix,
                               const string& cache_prefix,
                               vector<Word>& candidates)
{
    if (!Data::USE_CACHE_ONLY)
    {
        // n-gram word candidates
        Data::NGRAM->GetCandidates(prefix, Data::USE_BACKOFF, candidates);
        if (Data::DEBUG)
        {
            for (int i=0; i<(int)candidates.size(); ++i)
            {
                candidates.at(i).m_debug = "ngram prob: " + to_string(candidates.at(i).m_prob);
            }
        }
    }
    else
    {
        candidates.clear();
    }

    if (Data::USE_CACHE)
    {
        // update the candidates according to the cache
        Data::CACHE.UpdateCandidates(cache_prefix, Data::CACHE_LAMBDA, Data::CACHE_DYNAMIC_LAMBDA, candidates);
    }
}


float Suggestion::GetProbability(const string& prefix, 
                                 const string& cache_prefix, 
                                 const string& token, 
                                 string& debug_info)
{
    debug_info.clear();

    // Ngram::GetProbability returns a base-2 logarithm, not a linear probability.
    const float global_logp = Data::USE_CACHE_ONLY
        ? Data::NGRAM->m_unk_prob
        : Data::NGRAM->GetProbability(prefix, token, Data::USE_BACKOFF);

    if (global_logp != global_logp || global_logp > 0.0f ||
        global_logp == -numeric_limits<float>::infinity())
        throw runtime_error("Invalid global log2 probability for token: " + token);

    if (Data::DEBUG && !Data::USE_CACHE_ONLY)
        debug_info = "ngram prob: " + to_string(pow(2.0, global_logp));

    if (!Data::USE_CACHE) return global_logp;

    const int cache_count = Data::CACHE.GetCount(cache_prefix);
    if (cache_count < 0) throw runtime_error("Negative cache context count");
    if (cache_count == 0) return global_logp;

    const int token_count = Data::CACHE.GetCount(cache_prefix, token);
    if (token_count < 0 || token_count > cache_count)
        throw runtime_error("Inconsistent cache counts for token: " + token);

    double cache_weight = Data::CACHE_LAMBDA;
    double global_weight = 1.0 - cache_weight;
    if (Data::CACHE_DYNAMIC_LAMBDA)
    {
        // gamma = 1; calculate each weight directly to avoid cancellation.
        global_weight = 1.0 / (static_cast<double>(cache_count) + 1.0);
        cache_weight = static_cast<double>(cache_count) * global_weight;
    }
    if (Data::USE_CACHE_ONLY)
    {
        global_weight = 0.0;
        cache_weight = 1.0;
    }
    if (!(cache_weight >= 0.0 && cache_weight <= 1.0) ||
        !(global_weight >= 0.0 && global_weight <= 1.0))
        throw runtime_error("Invalid interpolation weight");

    if (Data::DEBUG)
        debug_info += ", in cache: " + to_string(token_count) + "/" + to_string(cache_count);

    // No cache contribution: compute in log space, avoiding underflow.
    if (token_count == 0 || cache_weight == 0.0)
    {
        if (global_weight > 0.0)
            return static_cast<float>(global_logp + log(global_weight) / log(2.0));
        // Legacy unknown-token fallback for a pure-cache configuration.
        return Data::NGRAM->m_unk_prob;
    }

    const double cache_p = static_cast<double>(token_count) / cache_count;
    const double mixture = global_weight * pow(2.0, global_logp) + cache_weight * cache_p;
    // Reject invalid probabilities rather than clipping them.
    if (!(mixture > 0.0 && mixture <= 1.0))
        throw runtime_error("Invalid interpolated probability for token: " + token);

    return static_cast<float>(log(mixture) / log(2.0));
}


int Suggestion::GetRank(const vector<Word>& candidates, const string& ref)
{
    for (int i=0; i<(int)candidates.size(); i++)
    {
        if (candidates.at(i).m_token == ref)
        {
            return i+1;
        }
    }

    return 0;
}

int Suggestion::Is_in(const vector<Word>& candidates, const string& ref, const int top_n)
{
    int end = top_n < candidates.size() ? top_n : candidates.size();
    for (int i=0; i<end; i++)
    {
        if (candidates.at(i).m_token == ref)
        {
            return 1;
        }
    }

    return 0;
}

void Suggestion::ReadScope(const string& scope_file_name)
{
    m_class_scope_begins.clear();
    m_class_scope_ends.clear();
    m_method_scope_begins.clear();
    m_method_scope_ends.clear();
    m_related_files.clear();

    ifstream fin(scope_file_name.c_str());
    if (!fin) throw runtime_error("Cannot open scope file: " + scope_file_name);
    string line;

    vector<string> items;

    while (getline(fin, line))
    {
        if (startswith(line, "<class>"))
        {
            while (getline(fin, line))
            {
                if (startswith(line, "</class>"))
                {
                    break;
                }

                Split(line, items);
                m_class_scope_begins.insert(atoi(items.at(0).c_str()));
                m_class_scope_ends.insert(atoi(items.at(1).c_str()));
            }
        }
        if (startswith(line, "<method>"))
        {
            while (getline(fin, line))
            {
                if (startswith(line, "</method>"))
                {
                    break;
                }

                Split(line, items);
                m_method_scope_begins.insert(atoi(items.at(0).c_str()));
                m_method_scope_ends.insert(atoi(items.at(1).c_str()));
            }
        }
        if (startswith(line, "<file>"))
        {
            while (getline(fin, line))
            {
                if (startswith(line, "</file>"))
                {
                    break;
                }

                m_related_files.push_back(line);
            }
        }
    }
}


