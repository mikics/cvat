// Copyright (C) CVAT.ai Corporation
//
// SPDX-License-Identifier: MIT

import React, { useEffect, useRef, useState } from 'react';
import { Row, Col } from 'antd/lib/grid';
import Input from 'antd/lib/input';
import Text from 'antd/lib/typography/Text';
import { QuestionCircleOutlined } from '@ant-design/icons';

import { PluginEntryPoint, ComponentBuilder } from 'components/plugins-entrypoint';
import CVATTooltip from 'components/common/cvat-tooltip';
import { MLModel, ModelKind } from 'cvat-core-wrapper';

const EXTRAS_PATH = 'aiTools.interactors.extras';

interface InteractionPrompts {
    pos_points: number[][];
    neg_points: number[][];
    obj_bbox: number[][];
}

interface TextPromptPlugin {
    name: string;
    description: string;
    cvat: {
        lambda: {
            call: {
                enter: (
                    plugin: TextPromptPlugin,
                    taskID: number,
                    model: MLModel,
                    args: Record<string, unknown>,
                ) => Promise<void>;
            };
        };
    };
    data: {
        textPrompt: string;
    };
}

const plugin: TextPromptPlugin = {
    name: 'Interactor text prompts',
    description: 'Sends a free-text prompt to interactors that support text prompts',
    cvat: {
        lambda: {
            call: {
                async enter(self, taskID, model, args) {
                    if (model.kind === ModelKind.INTERACTOR && model.supportsTextPrompts && self.data.textPrompt) {
                        // An enter callback cannot replace the arguments of the wrapped method,
                        // so the request body is extended in place.
                        // eslint-disable-next-line no-param-reassign
                        args.text_prompts = [self.data.textPrompt];
                    }
                },
            },
        },
    },
    data: {
        textPrompt: '',
    },
};

interface Props {
    targetProps: { isActivated: boolean };
    targetState: { mode: string };
    submitInteraction: (prompts: InteractionPrompts) => void;
}

function TextPromptComponent(props: Props): JSX.Element {
    const { targetProps, targetState, submitInteraction } = props;
    const [textPrompt, setTextPrompt] = useState(plugin.data.textPrompt);
    const isInteracting = targetProps.isActivated && targetState.mode === 'interaction';
    const wasInteracting = useRef(isInteracting);

    useEffect(() => {
        // The AI tools send the first request after a click on the canvas.
        // With a text prompt, the model can already answer when the interaction starts.
        if (isInteracting && !wasInteracting.current && plugin.data.textPrompt) {
            submitInteraction({ pos_points: [], neg_points: [], obj_bbox: [] });
        }
        wasInteracting.current = isInteracting;
    }, [isInteracting, submitInteraction]);

    return (
        <>
            <Row justify='start'>
                <Col>
                    <Text className='cvat-text-color'>Text prompt </Text>
                    <CVATTooltip
                        title={
                            'Optional. If set, starting an interaction sends the prompt to the model right away. ' +
                            'Clicks on the canvas are sent together with the prompt.'
                        }
                    >
                        <QuestionCircleOutlined />
                    </CVATTooltip>
                </Col>
            </Row>
            <Row>
                <Col span={24}>
                    <Input
                        className='cvat-tools-interactor-text-prompt'
                        allowClear
                        placeholder='Describe the objects to find'
                        value={textPrompt}
                        onChange={(event) => {
                            setTextPrompt(event.target.value);
                            plugin.data.textPrompt = event.target.value.trim();
                        }}
                    />
                </Col>
            </Row>
        </>
    );
}

function shouldBeRendered(_props: object = {}, state: object = {}): boolean {
    const { activeInteractor } = state as { activeInteractor?: MLModel | null };
    return !!activeInteractor?.supportsTextPrompts;
}

const builder: ComponentBuilder = ({ core, actionCreators, store }) => {
    core.plugins.register(plugin);
    store.dispatch(actionCreators.addUIComponent(EXTRAS_PATH, TextPromptComponent, { shouldBeRendered }));

    return {
        name: plugin.name,
        destructor: () => {
            // core plugins cannot be unregistered, so make the request hook a no-op
            plugin.data.textPrompt = '';
            store.dispatch(actionCreators.removeUIComponent(EXTRAS_PATH, TextPromptComponent));
        },
    };
};

function register(): void {
    if (Object.prototype.hasOwnProperty.call(window, 'cvatUI')) {
        (window as any as { cvatUI: { registerComponent: PluginEntryPoint } })
            .cvatUI.registerComponent(builder);
    }
}

window.addEventListener('plugins.ready', register, { once: true });
