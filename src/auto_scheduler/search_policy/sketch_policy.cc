/*
 * Licensed to the Apache Software Foundation (ASF) under one
 * or more contributor license agreements.  See the NOTICE file
 * distributed with this work for additional information
 * regarding copyright ownership.  The ASF licenses this file
 * to you under the Apache License, Version 2.0 (the
 * "License"); you may not use this file except in compliance
 * with the License.  You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing,
 * software distributed under the License is distributed on an
 * "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
 * KIND, either express or implied.  See the License for the
 * specific language governing permissions and limitations
 * under the License.
 */

/*!
 * \file auto_scheduler/search_policy/sketch_search_policy.h
 * \brief The search policy that searches in a hierarchical search space defined by sketches.
 * The policy randomly samples programs from the space defined by sketches
 * and use evolutionary search to fine-tune them.
 */

#include "sketch_policy.h"

#include <tvm/runtime/registry.h>
#include <tvm/support/parallel_for.h>

#include <algorithm>
#include <iomanip>
#include <limits>
#include <memory>
#include <queue>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "sketch_policy_rules.h"

namespace tvm {
namespace auto_scheduler {

/********** Sketch generation rules **********/
static RuleSkipStage rule_skip_stage;
static RuleAlwaysInline rule_always_inline;
static RuleMultiLevelTiling rule_multi_level_tiling;
static RuleMultiLevelTilingWithFusion rule_multi_level_tiling_with_fusion;
static RuleAddCacheRead rule_add_cache_read_stage;
static RuleAddCacheWrite rule_add_cache_write_stage;
static RuleAddRfactor rule_add_rfactor;
static RuleCrossThreadReduction rule_cross_thread_reduction;
static RuleSimplifyComputeWithConstTensor rule_simplify_compute_with_const_tensor;
static RuleSpecialComputeLocationGPU rule_special_compute_location_gpu;

/********** Init population rules **********/
static InitFillTileSize init_fill_tile_size;
static InitChangeComputeLocation init_change_compute_location;
static InitParallel init_parallel;
static InitUnroll init_unroll;
static InitVectorization init_vectorization;
static InitThreadBind init_thread_bind;

/********** Sketch policy **********/
TVM_REGISTER_NODE_TYPE(SketchPolicyNode);

SketchPolicy::SketchPolicy(SearchTask task, CostModel program_cost_model,
                           Map<String, ObjectRef> params, int seed, int verbose,
                           Optional<Array<SearchCallback>> init_search_callbacks) {
  auto node = make_object<SketchPolicyNode>();
  node->search_task = std::move(task);
  node->program_cost_model = std::move(program_cost_model);
  node->rand_gen = std::mt19937(seed);
  node->params = std::move(params);
  node->verbose = verbose;
  node->sample_init_min_pop_ =
      GetIntParam(node->params, SketchParamKey::SampleInitPopulation::min_population);

  if (init_search_callbacks) {
    PrintTitle("Call init-search callbacks", verbose);
    // Candidates:
    // - auto_scheduler.PreloadMeasuredStates: Load already measured states to
    //   `measured_states_set_`, `measured_states_vector_` and `measured_states_throughputs_`.
    // - auto_scheduler.PreloadCustomSketchRule: Add user custom sketch rules to `sketch_rules`,
    //   these rules will be processed prior to the default rules.
    node->RunCallbacks(init_search_callbacks.value());
  }

  // NOTE: There are strong dependency among the rules below,
  // so the order to push them into the vector should be considered carefully.
  if (IsCPUTask(node->search_task)) {
    // Sketch Generation Rules
    node->sketch_rules.push_back(&rule_always_inline);
    node->sketch_rules.push_back(&rule_simplify_compute_with_const_tensor);
    node->sketch_rules.push_back(&rule_add_rfactor);
    node->sketch_rules.push_back(&rule_add_cache_write_stage);
    node->sketch_rules.push_back(&rule_multi_level_tiling_with_fusion);
    node->sketch_rules.push_back(&rule_multi_level_tiling);
    node->sketch_rules.push_back(&rule_skip_stage);

    // Initial Population Generation Rules
    node->init_rules.push_back(&init_fill_tile_size);
    node->init_rules.push_back(&init_change_compute_location);
    node->init_rules.push_back(&init_parallel);
    node->init_rules.push_back(&init_unroll);
    node->init_rules.push_back(&init_vectorization);

    // Mutation Rules for Evolutionary Search
    node->mutation_rules.push_back(std::make_shared<MutateTileSize>(0.90));
    node->mutation_rules.push_back(std::make_shared<MutateAutoUnroll>(0.04));
    node->mutation_rules.push_back(std::make_shared<MutateComputeLocation>(0.05));
    node->mutation_rules.push_back(std::make_shared<MutateParallel>(0.01));
  } else if (IsGPUTask(node->search_task)) {
    // Sketch Generation Rules
    if (node->search_task->target->GetAttr<String>("device", "") == "mali") {
      node->sketch_rules.push_back(&rule_always_inline);
      node->sketch_rules.push_back(&rule_simplify_compute_with_const_tensor);
      node->sketch_rules.push_back(&rule_add_rfactor);
      node->sketch_rules.push_back(&rule_add_cache_write_stage);
      node->sketch_rules.push_back(&rule_multi_level_tiling_with_fusion);
      node->sketch_rules.push_back(&rule_multi_level_tiling);
      node->sketch_rules.push_back(&rule_skip_stage);
    } else {
      node->sketch_rules.push_back(&rule_add_cache_read_stage);
      node->sketch_rules.push_back(&rule_special_compute_location_gpu);
      node->sketch_rules.push_back(&rule_always_inline);
      node->sketch_rules.push_back(&rule_simplify_compute_with_const_tensor);
      node->sketch_rules.push_back(&rule_cross_thread_reduction);
      node->sketch_rules.push_back(&rule_add_cache_write_stage);
      node->sketch_rules.push_back(&rule_multi_level_tiling_with_fusion);
      node->sketch_rules.push_back(&rule_multi_level_tiling);
      node->sketch_rules.push_back(&rule_skip_stage);
    }

    // Initial Population Generation Rules
    node->init_rules.push_back(&init_fill_tile_size);
    node->init_rules.push_back(&init_thread_bind);
    node->init_rules.push_back(&init_unroll);

    if (node->search_task->target->GetAttr<String>("device", "") == "mali") {
      node->init_rules.push_back(&init_vectorization);
    }

    // Mutation Rules for Evolutionary Search
    node->mutation_rules.push_back(std::make_shared<MutateTileSize>(0.90));
    node->mutation_rules.push_back(std::make_shared<MutateAutoUnroll>(0.10));
  } else {
    LOG(FATAL) << "No default sketch rules for target: " << node->search_task->target;
  }

  data_ = std::move(node);
}

State SketchPolicyNode::Search(int n_trials, int early_stopping, int num_measure_per_iter,
                               ProgramMeasurer measurer) {
  num_measure_per_iter_ = num_measure_per_iter;

  if (n_trials <= 1) {
    // No measurement is allowed
    const Array<State>& best_states = SearchOneRound(0);
    ICHECK_GT(best_states.size(), 0);
    return best_states[0];
  } else {
    int num_random =
        static_cast<int>(GetDoubleParam(params, SketchParamKey::eps_greedy) * num_measure_per_iter);
    early_stopping = early_stopping < 0 ? std::numeric_limits<int>::max() >> 1 : early_stopping;
    measurer->Reset();

    int ct = 0;
    int empty_retry_count = GetIntParam(params, SketchParamKey::empty_retry_count);
    Array<State> best_states, random_states;
    Array<MeasureInput> inputs;
    Array<MeasureResult> results;
    while (ct < n_trials) {
      if (!inputs.empty()) {
        auto t_begin = std::chrono::high_resolution_clock::now();

        // Retrain the cost model before the next search round
        PrintTitle("Train cost model", verbose);
        program_cost_model->Update(inputs, results);

        PrintTimeElapsed(t_begin, "training", verbose);
      }

      // Search one round to get promising states
      PrintTitle("Search", verbose);
      best_states = SearchOneRound(num_random * 3, &random_states);

      // Infer bound. This is necessary for computing the correct ToStr() for redundancy check
      best_states = search_task->compute_dag.InferBound(best_states);
      random_states = search_task->compute_dag.InferBound(random_states);

      // Pick `num_measure_per_iter` states to measure, check hash to remove already measured state
      // Also pick some random states to do eps-greedy
      inputs = PickStatesWithEpsGreedy(best_states, random_states, n_trials - ct);

      // Currently it's hard to detect if all of the search space has been traversed
      // Stop if no extra valid states found in several retries
      if (inputs.empty()) {
        if (empty_retry_count-- > 0) {
          continue;
        } else {
          StdCout(verbose) << "It seems all candidates in the search space have been measured."
                           << std::endl;
          break;
        }
      } else {
        // Reset the retry count
        empty_retry_count = GetIntParam(params, SketchParamKey::empty_retry_count);
      }

      // Measure candidate states
      PrintTitle("Measure", verbose);
      results = measurer->Measure(search_task, GetRef<SearchPolicy>(this), inputs);
      ct += inputs.size();

      // Check if reach the early stopping condition
      if (ct - measurer->best_ct[search_task->workload_key] > early_stopping &&
          measurer->has_valid.count(search_task->workload_key)) {
        StdCout(verbose) << "Stop early since no performance improvement in the last "
                         << early_stopping << " measurements trials.\n";
        break;
      }

      // Update measured states throughputs. These states will join the EvolutionarySearch in later
      // search rounds.
      for (const auto& res : results) {
        measured_states_throughputs_.push_back(1.0 / FloatArrayMean(res->costs));
      }
    }
    PrintTitle("Done", verbose);

    return measurer->best_state[search_task->workload_key];
  }
}

std::pair<Array<MeasureInput>, Array<MeasureResult>> SketchPolicyNode::ContinueSearchOneRound(
    int num_measure, ProgramMeasurer measurer) {
  num_measure_per_iter_ = num_measure;

  Array<State> best_states, random_states;
  Array<MeasureInput> inputs;
  Array<MeasureResult> results;
  int num_random = static_cast<int>(GetDoubleParam(params, "eps_greedy") * num_measure);

  // Search one round to get promising states
  PrintTitle("Search", verbose);
  best_states = SearchOneRound(num_random * 3, &random_states);

  // Infer bound. This is necessary for computing the correct ToStr() for redundancy check
  best_states = search_task->compute_dag.InferBound(best_states);
  random_states = search_task->compute_dag.InferBound(random_states);

  // Pick `num_measure_per_iter` states to measure, check hash to remove already measured state
  // Also pick some random states to do eps-greedy
  inputs = PickStatesWithEpsGreedy(best_states, random_states, num_measure);

  // Measure candidate states
  PrintTitle("Measure", verbose);
  results = measurer->Measure(search_task, GetRef<SearchPolicy>(this), inputs);

  // Update measured states throughputs. These states will join the EvolutionarySearch in later
  // search rounds.
  for (const auto& res : results) {
    measured_states_throughputs_.push_back(1.0 / FloatArrayMean(res->costs));
  }

  auto t_begin = std::chrono::high_resolution_clock::now();

  // Update the cost model
  PrintTitle("Train cost model", verbose);
  program_cost_model->Update(inputs, results);

  PrintTimeElapsed(t_begin, "training", verbose);

  return std::make_pair(std::move(inputs), std::move(results));
}

Array<State> SketchPolicyNode::SearchOneRound(int num_random_states, Array<State>* random_states) {
  // Get parameters
  int population = GetIntParam(params, SketchParamKey::EvolutionarySearch::population);
  int num_use_measured = std::min(
      static_cast<int>(measured_states_vector_.size()),
      static_cast<int>(
          GetDoubleParam(params, SketchParamKey::SampleInitPopulation::use_measured_ratio) *
          population));

  // 1. Generate sketches
  if (sketch_cache_.empty()) {
    sketch_cache_ = GenerateSketches();
  }

  // 2. Sample the init population
  Array<State> init_population = SampleInitPopulation(sketch_cache_);

  // 3. Perform evolutionary search.
  // Also insert already measured good states to the initial population
  std::vector<int> indices = Argsort(measured_states_throughputs_);
  for (int i = 0; i < num_use_measured; i++) {
    init_population.push_back(measured_states_vector_[indices[i]]);
  }
  // Sample some random states for eps-greedy
  if (num_random_states > 0 && random_states != nullptr) {
    *random_states = RandomSampleStates(init_population, &rand_gen, num_random_states);
  }
  return EvolutionarySearch(init_population, num_measure_per_iter_ * 2);
}

Array<State> SketchPolicyNode::GenerateSketches() {
  const State& init_state = search_task->compute_dag->init_state;

  // Two ping pong buffers to avoid copy
  Array<State> states_buf1{init_state}, states_buf2;
  Array<State>* pnow = &states_buf1;
  Array<State>* pnext = &states_buf2;

  // A map that maps state to its current working position (stage_id)
  std::unordered_map<State, int, ObjectHash, ObjectEqual> cur_stage_id_map;
  cur_stage_id_map[init_state] = static_cast<int>(init_state->stages.size()) - 1;

  // Derivation rule based enumeration
  Array<State> out_states;
  while (!pnow->empty()) {
    pnext->clear();
    for (const State& state : *pnow) {
      int stage_id = cur_stage_id_map[state];

      // Reaches to the terminal stage
      if (stage_id < 0) {
        out_states.push_back(state);
        continue;
      }

      // Try all derivation rules
      for (const auto& rule : sketch_rules) {
        auto cond = rule->MeetCondition(*this, state, stage_id);
        if (cond != SketchGenerationRule::ConditionKind::kSkip) {
          for (const auto& pair : rule->Apply(*this, state, stage_id)) {
            cur_stage_id_map[pair.first] = pair.second;
            pnext->push_back(pair.first);
          }
          // Skip the rest rules
          if (cond == SketchGenerationRule::ConditionKind::kApplyAndSkipRest) {
            break;
          }
        }
      }
    }
    std::swap(pnow, pnext);
  }

  // Hack for rfactor: Replace the split factor for rfactor to the undefined Expr(),
  // so later we can sample random value for the split factor.
  // Why don't we use Expr() when doing the split for rfactor at the first time?
  // Because during ApplySteps, a rfactor with undefined Expr() will crash TVM.
  // So rfactor with undefined Expr() will conflict with cache_write, cache_read, rfactor
  // in other stages
  for (size_t i = 0; i < out_states.size(); ++i) {
    auto state = out_states[i];
    auto pstate = state.CopyOnWrite();
    for (size_t step_id = 0; step_id < pstate->transform_steps.size(); ++step_id) {
      if (pstate->transform_steps[step_id]->IsInstance<RfactorStepNode>()) {
        ICHECK_GE(step_id, 1);
        int split_step_id = static_cast<int>(step_id - 1);
        auto step = pstate->transform_steps[split_step_id].as<SplitStepNode>();
        ICHECK(step != nullptr);
        pstate->transform_steps.Set(
            split_step_id, SplitStep(step->stage_id, step->iter_id, step->extent, {NullOpt},
                                     step->inner_to_outer));
      }
    }
    out_states.Set(i, std::move(state));
  }

  StdCout(verbose) << "Generate Sketches\t\t#s: " << out_states.size() << std::endl;
  return out_states;
}

Array<State> SketchPolicyNode::SampleInitPopulation(const Array<State>& sketches) {
  // Use this population as the parallel degree to do sampling
  int population = GetIntParam(params, SketchParamKey::EvolutionarySearch::population);

  auto tic_begin = std::chrono::high_resolution_clock::now();

  int fail_ct = 0;
  Array<State> out_states;
  std::vector<std::mt19937> rand_gens;
  rand_gens.reserve(population);
  for (int i = 0; i < population; i++) {
    rand_gens.push_back(std::mt19937(rand_gen()));
  }

  std::unordered_set<std::string> explored_state_strs;
  size_t iter = 1;
  size_t unchange_cnt = 0;



  while (static_cast<int>(out_states.size()) < sample_init_min_pop_) {
    std::vector<State> temp_states(population);

    



    // 원본
    // ---------------------------------------------------------------------

    // Sample a batch of states randomly
    
    support::parallel_for(0, population, [this, &temp_states, &sketches, &rand_gens](int index) {
      // Randomly choose a sketch
      State tmp_s = sketches[(rand_gens[index])() % sketches.size()];
      // Apply random annotation rules one by one
      bool valid = true;
      for (const auto& rule : init_rules) {
        if (rule->Apply(this, &tmp_s, &rand_gens[index]) ==
            PopulationGenerationRule::ResultKind::kInvalid) {
          valid = false;
          break;
        }
      }
      if (valid) {
        temp_states[index] = std::move(tmp_s);
      }
    });





    // ---------------------------------------------------------------------



    

    // 실험용
    // ======================================================================
    // int index = 0;
    // while(index < population){
    //   State tmp_s = sketches[0];
    //   // Apply random annotation rules one by one
    //   bool valid = false;

    //   // init fill tile size
    //   while (!valid) {
    //     std::cout << "Valid Rule " << ": " << tmp_s.ToStr() << "\n" << std::endl;
    //     auto validation = init_rules[0]->Apply(this, &tmp_s, &rand_gens[index]);
    //     valid = PopulationGenerationRule::ResultKind::kValid == validation ? true : false;
    //   }
    //   valid = false;

    //   // init thread bind
    //   while (!valid) {
    //     auto validation = init_rules[1]->Apply(this, &tmp_s, &rand_gens[index]);
    //     valid = PopulationGenerationRule::ResultKind::kValid == validation ? true : false;
    //   }
    //   valid = false;

    //   // init unroll
    //   while (!valid) {
    //     auto validation = init_rules[2]->Apply(this, &tmp_s, &rand_gens[index]);
    //     valid = PopulationGenerationRule::ResultKind::kValid == validation ? true : false;
    //   }

    //   temp_states[index] = std::move(tmp_s);
    //   index++;
    // }




  //   State tmp_s = sketches[0];
  //   bool valid = true;
  //   for (int index = 0 ; index < 10; index++){
  //     for (size_t i = 0; i < init_rules.size()-1; ++i) {
  //       auto& rule = init_rules[i];
  //       auto rule_ap = rule->Apply(this, &tmp_s, &rand_gens[index]);
  //       std::cout << "\nrule " << i << ": " << (rule_ap == PopulationGenerationRule::ResultKind::kValid ? "kValid" : "kInvalid") << "\n";
  //       if (rule_ap == PopulationGenerationRule::ResultKind::kValid) {
  //         std::cout << "Valid Rule " << i << ": " << tmp_s.ToStr() << "\n" << std::endl;
  //         std::cout << "" << std::endl;
  //       }
  //       // std::cout << tmp_s.ToStr() << std::endl;
  //       if (rule_ap == PopulationGenerationRule::ResultKind::kInvalid) {
  //         std::cout << "Invalid Rule " << i << ": " << tmp_s.ToStr() << "\n" << std::endl;
  //         std::cout << "" << std::endl;
  //         valid = false;
  //       }
  //     }
  //     if (valid) {
  //       temp_states[index] = std::move(tmp_s);
        
  //     }
  // }
    
  //   auto r0 = init_rules[0]->Apply(this, &tmp_s, &rand_gens[0]);
  //   std::cout << "rule0: " << (r0 == PopulationGenerationRule::ResultKind::kValid ? "kValid" : "kInvalid") << "\n";
  //   std::cout << tmp_s.ToStr() << std::endl;
    
  //   for (int i  = 0; i < 10 ; i++) {
  //     auto r1 = init_rules[1]->Apply(this, &tmp_s, &rand_gens[0]);
  //     std::cout << "rule1: " << (r1 == PopulationGenerationRule::ResultKind::kValid ? "kValid" : "kInvalid") << "\n";
  //     std::cout << tmp_s.ToStr() << std::endl;
  //   }


    
    
  //   auto r2 = init_rules[2]->Apply(this, &tmp_s, &rand_gens[2]);
  //   std::cout << "rule2: " << (r2 == PopulationGenerationRule::ResultKind::kValid ? "kValid" : "kInvalid") << "\n";
  //   std::cout << tmp_s.ToStr() << std::endl;



  //   // Sample a batch of states randomly
  //   support::parallel_for(0, population, [this, &temp_states, &sketches, &rand_gens](int index) {
  //     // Randomly choose a sketch
  //     State tmp_s = sketches[(rand_gens[index])() % sketches.size()];
  //     // Apply random annotation rules one by one
  //     bool valid = true;
  //     for (size_t i = 0; i < init_rules.size(); ++i) {
  //       auto& rule = init_rules[i];
  //       auto rule_ap = rule->Apply(this, &tmp_s, &rand_gens[index]);
  //       std::cout << "\nrule " << i << ": " << (rule_ap == PopulationGenerationRule::ResultKind::kValid ? "kValid" : "kInvalid") << "\n";
  //       if (rule_ap == PopulationGenerationRule::ResultKind::kValid && i == 1) {
  //         std::cout << "Valid Rule " << i << ": " << tmp_s.ToStr() << "\n" << std::endl;
  //         std::cout << "" << std::endl;
  //       }
  //       // std::cout << tmp_s.ToStr() << std::endl;
  //       if (rule_ap == PopulationGenerationRule::ResultKind::kInvalid && i == 1) {
  //         std::cout << "Invalid Rule " << i << ": " << tmp_s.ToStr() << "\n" << std::endl;
  //         std::cout << "" << std::endl;
  //         valid = false;
  //         break;
  //       }
  //     }
  //     if (valid) {
  //       temp_states[index] = std::move(tmp_s);
  //     }
  //   });

    // ======================================================================









    // Filter out the states that were failed to apply initial rules
    Array<State> cand_states;
    for (auto tmp_s : temp_states) {
      if (tmp_s.defined()) {
        cand_states.push_back(std::move(tmp_s));
      } else {
        fail_ct++;
      }
    }

    unchange_cnt++;
    if (!cand_states.empty()) {
      // Run the cost model to make filter out states that failed to extract features.
      // This may happen due to illegal schedules or the schedules that uses too much
      // memory on GPU.
      std::vector<float> pop_scores;
      pop_scores.reserve(cand_states.size());
      cand_states = search_task->compute_dag.InferBound(cand_states);
      PruneInvalidState(search_task, &cand_states);
      program_cost_model->Predict(search_task, cand_states, &pop_scores);

      for (size_t i = 0; i < cand_states.size(); i++) {
        const auto state_str = cand_states[i].ToStr();
        if (pop_scores[i] > -1e10 && explored_state_strs.count(state_str) == 0) {
          explored_state_strs.insert(state_str);
          out_states.push_back(std::move(cand_states[i]));
          unchange_cnt = 0;  // Reset the counter once we found a valid state
        } else {
          fail_ct++;
        }
      }
    }

    if (iter % 5 == 0) {
      double duration = std::chrono::duration_cast<std::chrono::duration<double>>(
                            std::chrono::high_resolution_clock::now() - tic_begin)
                            .count();
      StdCout(verbose) << "Sample Iter: " << iter << std::fixed << std::setprecision(4)
                       << "\t#Pop: " << out_states.size() << "\t#Target: " << sample_init_min_pop_
                       << "\tfail_ct: " << fail_ct << "\tTime elapsed: " << std::fixed
                       << std::setprecision(2) << duration << std::endl;
    }

    if (unchange_cnt == 5) {
      // Reduce the target size to avoid too-long time in this phase if no valid state was found
      // in the past iterations
      if (sample_init_min_pop_ > 1) {
        sample_init_min_pop_ /= 2;
        StdCout(verbose) << "#Target has been reduced to " << sample_init_min_pop_
                         << " due to too many failures or duplications" << std::endl;
      }
      unchange_cnt = 0;
    }
    iter++;
  }

  double duration = std::chrono::duration_cast<std::chrono::duration<double>>(
                        std::chrono::high_resolution_clock::now() - tic_begin)
                        .count();
  StdCout(verbose) << "Sample Initial Population\t#s: " << out_states.size()
                   << "\tfail_ct: " << fail_ct << "\tTime elapsed: " << std::fixed
                   << std::setprecision(2) << duration << std::endl;
  return out_states;
}

Array<State> SketchPolicyNode::EvolutionarySearch(const Array<State>& init_population,
                                                  int out_size) {
  Array<State> best_states;
  auto tic_begin = std::chrono::high_resolution_clock::now();

  size_t population = GetIntParam(params, SketchParamKey::EvolutionarySearch::population);
  double mutation_prob = GetDoubleParam(params, SketchParamKey::EvolutionarySearch::mutation_prob);
  int num_iters = GetIntParam(params, SketchParamKey::EvolutionarySearch::num_iters);

  bool is_cost_model_reasonable = !program_cost_model->IsInstance<RandomModelNode>();
  if (!is_cost_model_reasonable && num_iters > 2) {
    num_iters = 2;
    StdCout(verbose) << "GA iteration number has been adjusted to " << num_iters
                     << " due to random cost model" << std::endl;
  }

  // Two ping pong buffers to avoid copy.
  Array<State> states_buf1{init_population}, states_buf2;
  states_buf1.reserve(population);
  states_buf2.reserve(population);
  Array<State>* pnow = &states_buf1;
  Array<State>* pnext = &states_buf2;

  // A heap to keep the best states during evolution
  using StateHeapItem = std::pair<State, float>;
  auto cmp = [](const StateHeapItem& left, const StateHeapItem& right) {
    return left.second > right.second;
  };
  std::vector<StateHeapItem> heap;
  std::unordered_set<std::string> in_heap(measured_states_set_);
  heap.reserve(out_size);

  // auxiliary global variables
  std::vector<float> pop_scores;
  std::vector<double> pop_selection_probs;
  float max_score = -1e-10f;
  pop_scores.reserve(population);
  pop_selection_probs.reserve(population);
  std::uniform_real_distribution<> dis(0.0, 1.0);

  // mutation rules
  int mutation_success_ct, mutation_fail_ct;
  mutation_success_ct = mutation_fail_ct = 0;
  std::vector<float> rule_weights;
  std::vector<double> rule_selection_probs;
  for (const auto& rule : mutation_rules) {
    rule_weights.push_back(rule->weight);
  }
  ComputePrefixSumProb(rule_weights, &rule_selection_probs);

  // Genetic Algorithm
  for (int k = 0; k < num_iters + 1; ++k) {
    // Maintain the heap
    *pnow = search_task->compute_dag.InferBound(*pnow);
    PruneInvalidState(search_task, pnow);
    program_cost_model->Predict(search_task, *pnow, &pop_scores);

    for (size_t i = 0; i < pnow->size(); ++i) {
      const State& state = (*pnow)[i];
      std::string state_str = state.ToStr();

      if (in_heap.count(state_str) == 0) {
        if (static_cast<int>(heap.size()) < out_size) {
          heap.emplace_back((*pnow)[i], pop_scores[i]);
          std::push_heap(heap.begin(), heap.end(), cmp);
          in_heap.insert(state_str);
        } else if (pop_scores[i] > heap.front().second) {
          std::string old_state_str = heap.front().first.ToStr();
          in_heap.erase(old_state_str);
          in_heap.insert(state_str);

          std::pop_heap(heap.begin(), heap.end(), cmp);
          heap.back() = StateHeapItem(state, pop_scores[i]);
          std::push_heap(heap.begin(), heap.end(), cmp);
        }
        if (pop_scores[i] > max_score) {
          max_score = pop_scores[i];
        }
      }
    }

    // Print statistical information
    if (k % 5 == 0 || k == num_iters) {
      StdCout(verbose) << "GA Iter: " << k;
      if (!heap.empty()) {
        StdCout(verbose) << std::fixed << std::setprecision(4) << "\tMax score: " << max_score
                         << std::fixed << std::setprecision(4)
                         << "\tMin score: " << heap.front().second;
      } else {
        StdCout(verbose) << "\tMax score: N/A\tMin score: N/A";
      }
      StdCout(verbose) << "\t#Pop: " << heap.size() << "\t#M+: " << mutation_success_ct / (k + 1)
                       << "\t#M-: " << mutation_fail_ct / (k + 1) << std::endl;
    }
    if (k == num_iters) {
      break;
    }

    // Compute selection probability
    ComputePrefixSumProb(pop_scores, &pop_selection_probs);

    // TODO(merrymercy, comaniac): add crossover.

    // Do mutation
    while (pnext->size() < population) {
      State tmp_s = (*pnow)[RandomChoose(pop_selection_probs, &rand_gen)];

      if (dis(rand_gen) < mutation_prob) {
        const auto& rule = mutation_rules[RandomChoose(rule_selection_probs, &rand_gen)];
        if (rule->Apply(this, &tmp_s, &rand_gen) == PopulationGenerationRule::ResultKind::kValid) {
          pnext->push_back(std::move(tmp_s));
          mutation_success_ct++;
        } else {
          mutation_fail_ct++;
        }
      } else {
        pnext->push_back(std::move(tmp_s));
      }
    }

    std::swap(pnext, pnow);
    pnext->clear();
  }

  // Copy best states in the heap to out_states
  std::sort(heap.begin(), heap.end(), cmp);
  for (auto& item : heap) {
    best_states.push_back(std::move(item.first));
  }

  double duration = std::chrono::duration_cast<std::chrono::duration<double>>(
                        std::chrono::high_resolution_clock::now() - tic_begin)
                        .count();
  StdCout(verbose) << "EvolutionarySearch\t\t#s: " << best_states.size()
                   << "\tTime elapsed: " << std::fixed << std::setprecision(2) << duration
                   << std::endl;
  return best_states;
}

Array<MeasureInput> SketchPolicyNode::PickStatesWithEpsGreedy(const Array<State>& best_states,
                                                              const Array<State>& random_states,
                                                              int remaining_n_trials) {
  int num_random =
      static_cast<int>(GetDoubleParam(params, SketchParamKey::eps_greedy) * num_measure_per_iter_);
  int num_good = num_measure_per_iter_ - num_random;

  Array<MeasureInput> inputs;
  size_t offset_best = 0, offset_random = 0;

  while (static_cast<int>(inputs.size()) < std::min(num_measure_per_iter_, remaining_n_trials)) {
    State state;

    bool has_best = offset_best < best_states.size();
    bool has_random = offset_random < random_states.size();

    if (static_cast<int>(inputs.size()) < num_good) {
      // prefer best states
      if (has_best) {
        state = best_states[offset_best++];
      } else if (has_random) {
        state = random_states[offset_random++];
      } else {
        break;
      }
    } else {
      // prefer random states
      if (has_random) {
        state = random_states[offset_random++];
      } else if (has_best) {
        state = best_states[offset_best++];
      } else {
        break;
      }
    }

    // Check if it has already been measured
    std::string state_str = state.ToStr();
    if (!measured_states_set_.count(state_str)) {
      measured_states_set_.insert(std::move(state_str));
      measured_states_vector_.push_back(state);
      inputs.push_back(MeasureInput(search_task, state));
    }
  }

  return inputs;
}

/********** PreloadCustomSketchRule **********/
TVM_REGISTER_OBJECT_TYPE(PreloadCustomSketchRuleNode);

PreloadCustomSketchRule::PreloadCustomSketchRule(PackedFunc meet_condition_func,
                                                 PackedFunc apply_func, String rule_name) {
  auto node = make_object<PreloadCustomSketchRuleNode>();
  node->meet_condition_func = std::move(meet_condition_func);
  node->apply_func = std::move(apply_func);
  node->rule_name = std::move(rule_name);
  data_ = std::move(node);
}

void PreloadCustomSketchRuleNode::Callback(SearchPolicyNode* policy) {
  CHECK(policy->IsInstance<SketchPolicyNode>());
  auto sketch_policy = dynamic_cast<SketchPolicyNode*>(policy);
  sketch_policy->sketch_rules.push_back(
      new RuleCustomSketch(meet_condition_func, apply_func, rule_name));
  StdCout(policy->verbose) << "Custom sketch rule \"" << rule_name << "\" added." << std::endl;
}

TVM_REGISTER_GLOBAL("auto_scheduler.SketchPolicy")
    .set_body_typed([](SearchTask task, CostModel program_cost_model, Map<String, ObjectRef> params,
                       int seed, int verbose,
                       Optional<Array<SearchCallback>> init_search_callbacks) {
      return SketchPolicy(task, program_cost_model, params, seed, verbose, init_search_callbacks);
    });

TVM_REGISTER_GLOBAL("auto_scheduler.SketchPolicyGenerateSketches")
    .set_body_typed([](SketchPolicy policy) { return policy->GenerateSketches(); });

TVM_REGISTER_GLOBAL("auto_scheduler.SketchPolicySampleInitialPopulation")
    .set_body_typed([](SketchPolicy policy) {
      const Array<State>& sketches = policy->GenerateSketches();

      Array<State> init_population = policy->SampleInitPopulation(sketches);
      return init_population;
    });

TVM_REGISTER_GLOBAL("auto_scheduler.SketchPolicyEvolutionarySearch")
    .set_body_typed([](SketchPolicy policy, Array<State> init_population, int out_size) {
      Array<State> states = policy->EvolutionarySearch(init_population, out_size);
      return states;
    });

TVM_REGISTER_GLOBAL("auto_scheduler.PrintTitle").set_body_typed([](std::string title) {
  PrintTitle(title, 1);
});

TVM_REGISTER_GLOBAL("auto_scheduler.PreloadCustomSketchRule")
    .set_body_typed([](PackedFunc meet_condition_func, PackedFunc apply_func, String rule_name) {
      return PreloadCustomSketchRule(meet_condition_func, apply_func, rule_name);
    });

PopulationGenerationRule::ResultKind Mutate_tmp(SketchPolicyNode* policy, State* state,
                                                           std::mt19937* rand_gen){
    // 어느 타일에 블록, 스레드를 바인딩할지 후보를 수집 
  // (후보 : root stage가 tiling이 가능한 애들)

  // stage 중 compute at이 kIter인 stage의 루트 stage를 찾음
  std::set<int> multi_level_tiling_root_set;
  for (size_t stage_id = 0; stage_id < (*state)->stages.size(); ++stage_id) {

    // multi-level tiling이 가능한 operation들 (matmul, conv2d 등 dot product, reduction 연산 포함)
    if (NeedsMultilevelTiling(policy->search_task, *state, stage_id)) {
      
      // 모든 stage는 compute_at을 가짐
      const Stage& stage = (*state)->stages[stage_id];
      
      // inlined된 stage는 루프가 사라졌으므로 바인딩 불가
      if (stage->compute_at == ComputeAtKind::kInlined) {
        continue;
      }


      // Stage마다 루프를 가진다.
      // dot product에서 곱셈(elemwise, 생산자), 덧셈(reduction, 소비자)으로 세분화 할 수 있다.
        // elemwise 연산은 생산자 루프를 가진다. (공간축)
        // reduction 연산은 소비자 루프를 가진다. (공간축, 축소축) 
        // 라고 말할 수 있음

      // Ansor는 멀티레벨 타일링 대상 중, crossthreadreduction를 root에 두기로 설계함(즉, reduction 연산이 anchor가 됨)
        // Why? :
        // Reduction 연산은 병렬화가 어렵기 때문에 따로 처리한다. 따라서 소비자 루프를 벗어나지 않는 게 좋음

      // Crossthreadreduction : 
        // Reduction은 병렬화를 위해 여러 "스레드"에 걸쳐서 수행해야함.
        // 따라서 스케치에서 이미 RuleCrossThreadReduction로 스레드 바인딩이 됨
        // Crossthreadreduction 예시 : 
          // (1+2+3+4+5+7+8)을 4개의 스레드로 나누고 (1+2) + (3+4) + (5+6) + (7+8) -> (1+2+3+4) + (5+6+7+8) -> (1+2+3+4+5+6+7+8) 이렇게 병렬화


      // RuleCrossThreadReduction : 
        // Reduction 연산이 root에 있고, crossthreadreduction가 필요한 경우에 적용되는 룰
        // 이 stage의 바깥 루프들을 fuse하고, fused iterator를 blockIdx.x에 바인딩
      
      else if (stage->compute_at != ComputeAtKind::kIter) {
        // This stage is not multi-level tiled,
        // so it must be produced by RuleCrossThreadReduction.
        ICHECK(HasCrossThreadReduction(*state, stage_id));
      }


      // 이제 진짜 binding이 가능한 후보들 (compute_at이 kIter인 애들)
      else {
        // 해당 스테이지가 붙어있는 루트(부모 stage)를 attach_map에서 찾아서 그 루트의 stage id를 set에 추가

        // attach_map은 State가 아니라 StateNode에 있음
        // state : State 포인터
        // (*state) : State 객체 (포인터 역참조) (State : ObjectRef 상속)
        // (*state)-> : StateNode 포인터 (ObjectRef의 operator->() 호출)
        // (*state)->attach_map : StateNode의 멤버 변수 attach_map
        // == state->get()->attach_map
        // == state->operator->()->attach_map

        // attatch_map
          // key : stage id
          // value : 루트(부모 stage)의 iterator(value)
        // res->first : stage_id
        // res->second : (parent_stage_id, attach_iterator)
        const auto res = (*state)->attach_map->stage_to_attach_iter.find(stage_id);
        ICHECK(res != (*state)->attach_map->stage_to_attach_iter.end());

        // compute_at이 kIter인 경우, stage가 루트의 루프 밑에 있기 때문에 독립적인 루프가 없음
        // 따라서 루트의 루프에 바인딩 해야함. -> 루트 stage id를 수집
        multi_level_tiling_root_set.insert(res->second.first);    // res->second.first : 루트 stage id
      }
    }
  }

  // 현재 state에 대해 bound(유효 범위)를 추론, 새 state로 갱신
  *state = policy->search_task->compute_dag.InferBound(*state);

  for (int stage_id = (*state)->stages.size() - 1; stage_id >= 0; --stage_id) {
    const Stage& stage = (*state)->stages[stage_id];

    if (stage->compute_at == ComputeAtKind::kInlined || stage->op_type == StageKind::kPlaceholder) {
      continue;
    }

    // Deal with the cross-thread reduction generated by RuleCrossThreadReduction
    
    // 아래는 RuleCrossThreadReduction을 그대로 적용
    // RuleCrossThreadReduction을 : reduction stage의 공간축을 fuse하고 blockx에 바인딩

    // crossthreadreduction을 보장
    if (HasCrossThreadReduction(*state, stage_id)) {
      // root가 아닐 때는 건드리지 않음
      if (stage->compute_at != ComputeAtKind::kRoot) {
        continue;
      }

      Iterator fused_it;
      *state = std::move(FuseAllOuterSpaceIterators(*state, stage_id, &fused_it));
      state->bind(stage_id, fused_it, IteratorAnnotation::kBlockX);
      continue;
    }

    // 이미 스레드에 바인딩이 되어있으면 패스
    // Skip if this stage has already been annotaed with threadIdx.x
    if (HasAnnotatedIter(stage, IteratorAnnotation::kThreadX)) {
      continue;
    }


    if (stage->compute_at == ComputeAtKind::kRoot) {
      // This stage has not been tiled, but in GPU schedule, we must tile the root stage
      // to do thread binding

      // multi_level_tiling_root_set에 들어가지 않은 stage에 대해
        // (mlt 대상 아님 && root)인 stage에 대해
      if (!multi_level_tiling_root_set.count(stage_id)) {
        Iterator fused_it;
        *state = FuseAllOuterSpaceIterators(*state, stage_id, &fused_it);

        // warp size 이하면 threadx에 바인딩
        if (GetExtent(fused_it) <= policy->search_task->hardware_params->warp_size) {
          state->bind(stage_id, fused_it, IteratorAnnotation::kThreadX);
        } 

        // warp size 초과면 warp size로 쪼개서 blockx, threadx에 바인딩
        else {
          // Set threadIdx.x = default_warp_size by default.
          // The later EvolutionarySearch will try more possibility

          // 일단 스레드 수를 warp size로 설정하고 나머지는 EvolutionarySearch에서 탐색
          const auto& split_its = state->split(
              stage_id, fused_it, {Integer(policy->search_task->hardware_params->warp_size)});
          // split_its[1](안쪽)을 thread에 -> 스레드 수를 warp size로 고정
          // split_its[0](바깥쪽)을 block에 -> 남은 길이/warp size 만큼 블록 수가 결정됨
          state->bind(stage_id, split_its[0], IteratorAnnotation::kBlockX);
          state->bind(stage_id, split_its[1], IteratorAnnotation::kThreadX);
        }
        continue;
      }

      // multi_level_tiling_root_set에 들어간 stage에 대해
        // (mlt 대상 && Iter)의 루트 stage에 대해
      // 멀티레벨 타일링이 적용된 루트 stage에 대해 3단 타일을 block, vthread, thread에 바인딩
        // 여기에 CrossThreadReduction은 없음 (위에서 처리했음)
        // 
      // Otherwise, this is a tiled root stage, we assume it should be tiled with 3 space level
      // in the outer iterators.
      // The remaining part deals with the thread binding for multi-level tiled stages

      // 
      auto pop = stage->op.as<te::ComputeOpNode>();
      std::vector<Iterator> to_fuse;
      int total_space_extent = 1;
      for (const auto& i : pop->root_iter_vars()) {   // root_iter_vars() : transform 이전의 공간 축들
        // dom : iterator의 정의역 (range)
        ICHECK(i->dom.defined());
        const auto& pint = i->dom->extent.as<IntImmNode>();   // extent : for문의 범위
        ICHECK(pint);
        total_space_extent *= pint->value;    // 모든 extent 곱
      }

      bool check_min_thread_extent = true;
      // If the total space extent is too small, disable the check of minimal thread extent

      // 만약 공간 축의 전체 길이가 warp size * 2 이하면 threadIdx.x가 warp size보다 작아도 허용
      // 대충 warp size * 2를 기준으로 함 (휴리스틱하게 결정한듯)
      if (total_space_extent <= policy->search_task->hardware_params->warp_size * 2) {
        check_min_thread_extent = false;
      }


      // iterator 이름이 ".0", ".1", ".2"로 끝나는 애들을 각각 block, vthread, thread에 바인딩

      // Block
      // Fuse the outermost space tile as blockIdx
      // block의 outermost 루프 수집
      for (size_t i = 0; i < pop->axis.size(); i++) {
        const auto& it = (*state)->stages[stage_id]->iters[i];
        // There may be some iterators that are marked with no split, stop if reaches next
        // tiling level
        // 중간에 ".0"으로 끝나지 않는 애가 나오면 중단
        if (!StrEndsWith(it->name, ".0")) {
          break;
        }
        to_fuse.push_back(it);
      }
      // 앞에서 수집한 루프 fuse
      // ".0"으로 끝나는 게 연속으로 나온 애들끼리 fuse
      const auto& blockidx_it = state->fuse(stage_id, to_fuse);
      state->bind(stage_id, blockidx_it, IteratorAnnotation::kBlockX);


      // Virtual Thread
      // vthread : 루프를 독립적인 축으로 나눠서 다룰 수 있음
        // bank conflict, 데이터 캐싱 구조 분리, locality 향상 등 여러 장점이 있음

        // bank conflict : 
          // 빠른 접근을 위해 글로벌 메모리에서 데이터를 가져와서 공유 메모리 s[i]에 저장함
          // 이후 스레드들은 bank에 접근해서 데이터를 읽음

          // bank : 높은 대역폭을 위해 포트를 1개만 두는 것이 아니라 여러 bank로 나눠둠
          //        덕분에 최대 32개를 한 번에 읽을 수 있음 
          //        bank는 s[0..31], s[32..63], ... 이런 식으로 나눠어짐 (bank 0 : s[0,32 ..], bank 1 : s[1,33 ..] ...)
          //        따라서 스레드 32개가 s[0] ~ s[31]을 읽는 경우, 32개를 병렬로 처리 가능

      // vthread : shared memory에 접근할 때 bank conflict를 줄이기 위함 (bank conflict : 여러 스레드가 같은 bank에 접근하는 현상)
        // 보통 글로벌 메모리에서 데이터를 가져올 때, s[t*stride] = A[t] 같은 패턴으로 접근함
            // s : 공유 메모리, A : 글로벌 메모리
            // 스레드가 32개일 때, bank 인덱스는 (t*stride) % 32가 됨
        // stride가 1이면 32개 스레드가 각각 다른 bank에 접근하지만,
        // stride가 16이면 2개 bank에 각각 16개 스레드가 접근 -> bank conflict가 발생한다.
        // 따라서 vthread를 통해 s[t*16 + v]로 접근하게 하여 (t*16 + 1), (t*16 + 2), ... (t*16 + 16) 이런 식으로 접근하게 하여 bank conflict를 줄인다.
          // 아직 왜 vthread를 쓰는지 모르겠음. stride를 1로 하면 되는 거 아닌가?
          // 따라서 
        // 스레드가 여러 번 돌되, 매번 접근하는 주소가 다르게 되도록 셔플시킴
      // Fuse the second outermost space tile as vthread
      to_fuse.clear();
      for (size_t i = 1; i < pop->axis.size() + 1; i++) {
        const auto& it = (*state)->stages[stage_id]->iters[i];
        // There may be some iterators that are marked with no split, stop if reaches next
        // tiling level
        if (!StrEndsWith(it->name, ".1")) {
          break;
        }
        to_fuse.push_back((*state)->stages[stage_id]->iters[i]);
      }
      const auto& vthread_it = state->fuse(stage_id, to_fuse);
      // vthread extent가 8보다 클 경우 invalid
      if (GetExtent(vthread_it) > policy->search_task->hardware_params->max_vthread_extent) {   // max_vthread_extent : 8
        return PopulationGenerationRule::ResultKind::kInvalid;
      }
      state->bind(stage_id, vthread_it, IteratorAnnotation::kVThread);


      // Thread
      // Fuse the third outermost space tile as threadIdx
      to_fuse.clear();
      for (size_t i = 2; i < pop->axis.size() + 2; i++) {
        const auto& it = (*state)->stages[stage_id]->iters[i];
        // There may be some iterators that are marked with no split, stop if reaches next
        // tiling level
        if (!StrEndsWith(it->name, ".2")) {
          break;
        }
        to_fuse.push_back((*state)->stages[stage_id]->iters[i]);
      }
      const auto& threadidx_it = state->fuse(stage_id, to_fuse);

      // thread extent가 warp size보다 작으면 invalid
      if (check_min_thread_extent &&
          GetExtent(threadidx_it) < policy->search_task->hardware_params->warp_size) {
        return PopulationGenerationRule::ResultKind::kInvalid;
      }
      state->bind(stage_id, threadidx_it, IteratorAnnotation::kThreadX);
    }
    
    // cache_read(..., "shared") 같은 stage에 대해 cooperative fetching을 위해 threadx 바인딩
      // cooperative fetching : 여러 스레드가 협력해서 데이터를 가져오는 것
    else if (stage->compute_at == ComputeAtKind::kIter &&
               StrEndsWith(stage->op->name, ".shared")) {
      // Do cooperative fetching for the cache read stage.
      // Get spatial_split_step_ids from the root stage
      const auto& it = (*state)->attach_map->stage_to_attach_iter.find(stage_id);
      ICHECK(it != (*state)->attach_map->stage_to_attach_iter.end());
      Array<Integer> spatial_split_step_ids = GetSpatialSplitStepIds(*state, it->second.first);

      // Fuse all iterators to do cooperative fetching
      Iterator fused = state->fuse(stage_id, (*state)->stages[stage_id]->iters);
      // Split out an extra iterator for vectorization
      // The later EvolutionarySearch will try more possibility
      const auto& iters0 = state->split(stage_id, fused, {Integer(1)});
      // vectorize는 annotation step으로 취급
      state->vectorize(stage_id, iters0[1]);
      // Follow split to keep a same thread extent with the root stage
      // follow split step : 다른 split의 쪼갠 상태를 따라감
      // 여기의 경우에는 루트 stage를 따라감
      const auto& iters1 =
          state->follow_fused_split(stage_id, iters0[0], spatial_split_step_ids, 1, true);    
      state->bind(stage_id, iters1[1], IteratorAnnotation::kThreadX);
    }
  }
  return PopulationGenerationRule::ResultKind::kValid;


}

void Pstate(State &tmp_s){

  std::cout << tmp_s.ToStr() << std::endl;

}

void InferboundAndPrint_(const SketchPolicyNode* policy, const State* state) {
  State new_state = policy->search_task->compute_dag.InferBound(*state);
  LOG(INFO) << "Inferred bound state:\n" << new_state;
}


void PrintAuto_(ObjectRef &obj) {
  LOG(INFO) << obj;
}

}  // namespace auto_scheduler
}  // namespace tvm
